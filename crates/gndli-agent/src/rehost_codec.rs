//! Deterministic TOML codec, candidate refinement ladder, and fuzz-seed export for [`crate::rehost`].

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::codec::{decode_hex, encode_hex, format_hex_addr};
use crate::error::AgentError;
use crate::rehost::{
    MmioModel, REHOST_PROFILE_VERSION, RehostConfig, RehostFuzzSeedConfig, RehostProfile,
    RehostRegisterModel,
};

/// Default generic candidate values explored for data-like MMIO registers (no target answers).
pub(crate) const DEFAULT_DATA_CANDIDATES: &[u64] = &[
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x41, 0x42, 0x55, 0xaa, 0xff,
];

pub(crate) fn build_candidate_ladder(is_poll_reg: bool, config: &RehostConfig) -> Vec<MmioModel> {
    let mut out = Vec::new();
    let data_vals = if config.candidate_data_values.is_empty() {
        DEFAULT_DATA_CANDIDATES
    } else {
        config.candidate_data_values.as_slice()
    };

    if is_poll_reg {
        for bit in 0..8u32 {
            out.push(MmioModel::StatusReady {
                mask: 1u64 << bit,
                delay_reads: 1,
            });
        }
        for bit in 0..4u32 {
            out.push(MmioModel::Toggle {
                initial: 0,
                mask: 1u64 << bit,
            });
        }
        for bit in 0..8u32 {
            out.push(MmioModel::Constant(1u64 << bit));
        }
        out.push(MmioModel::Counter {
            initial: 0,
            step: 1,
        });
        out.push(MmioModel::StatusReady {
            mask: 0xffff_ffff,
            delay_reads: 1,
        });
        out.push(MmioModel::Toggle {
            initial: 0,
            mask: 0xffff_ffff,
        });
        out.push(MmioModel::Constant(0xffff_ffff));
    }

    for &v in data_vals {
        out.push(MmioModel::Constant(v));
    }
    out.push(MmioModel::Counter {
        initial: 1,
        step: 1,
    });
    if !data_vals.is_empty() {
        out.push(MmioModel::Fifo {
            items: data_vals.to_vec(),
            repeat: true,
        });
    }
    if !config.fuzz_seed.is_empty() {
        out.push(MmioModel::FuzzFed {
            data: config.fuzz_seed.clone(),
        });
    }
    if !is_poll_reg {
        out.push(MmioModel::StatusReady {
            mask: 1,
            delay_reads: 1,
        });
        out.push(MmioModel::Toggle {
            initial: 0,
            mask: 1,
        });
    }
    out
}

pub(crate) fn build_fuzz_seed_config(
    entry_pc: u64,
    models: &BTreeMap<u64, RehostRegisterModel>,
) -> RehostFuzzSeedConfig {
    let mut fuzz_mmio_addrs = Vec::new();
    let mut suggested_input_at = None;
    let mut seed_bytes = Vec::new();

    for reg in models.values() {
        if reg.reads == 0 && reg.first_was_write {
            continue;
        }
        fuzz_mmio_addrs.push(format_hex_addr(reg.base));
        let is_data_like = !matches!(reg.model, MmioModel::StatusReady { .. } | MmioModel::Zero);
        if suggested_input_at.is_none() && is_data_like {
            suggested_input_at = Some(format_hex_addr(reg.base));
        }
        match &reg.model {
            MmioModel::Constant(v) => {
                let w = (reg.size as usize).clamp(1, 8);
                seed_bytes.extend_from_slice(&v.to_le_bytes()[..w]);
            }
            MmioModel::Fifo { items, .. } => {
                for &v in items.iter().take(8) {
                    seed_bytes.push((v & 0xff) as u8);
                }
            }
            MmioModel::FuzzFed { data } => {
                let take = data.len().min(64);
                seed_bytes.extend_from_slice(&data[..take]);
            }
            MmioModel::Zero
            | MmioModel::Toggle { .. }
            | MmioModel::Counter { .. }
            | MmioModel::StatusReady { .. } => {}
        }
    }
    if suggested_input_at.is_none() {
        suggested_input_at = fuzz_mmio_addrs.first().cloned();
    }
    if seed_bytes.is_empty() {
        seed_bytes.extend_from_slice(&[0x00, 0x01, 0x41, 0x42]);
    }
    let seed_hex = encode_hex(&seed_bytes);
    let input_max_len = seed_bytes.len().clamp(64, 4_096);
    RehostFuzzSeedConfig {
        entry: format_hex_addr(entry_pc),
        fuzz_mmio_addrs,
        suggested_input_at,
        seed_bytes,
        seed_hex,
        input_max_len,
    }
}

pub(crate) fn encode_profile_toml(profile: &RehostProfile) -> String {
    let mut out = String::with_capacity(512);
    let _w = writeln!(out, "version = {}", profile.version);
    if let Some(ref b) = profile.board {
        let _w = writeln!(out, "board = {}", toml_quote(b));
    }
    let _w = writeln!(out, "arch = {}", toml_quote(&profile.arch));
    let _w = writeln!(out, "endian = {}", toml_quote(&profile.endian));
    let _w = writeln!(out, "entry = \"0x{:x}\"", profile.entry);
    let _w = writeln!(out, "load_addr = \"0x{:x}\"", profile.load_addr);
    if let Some(u) = profile.uart_base {
        let _w = writeln!(out, "uart_base = \"0x{u:x}\"");
    }
    for reg in profile.registers.values() {
        let _w = writeln!(out, "\n[[register]]");
        let _w = writeln!(out, "base = \"0x{:x}\"", reg.base);
        let _w = writeln!(out, "size = {}", reg.size);
        let _w = writeln!(out, "name = {}", toml_quote(&reg.name));
        let _w = writeln!(out, "first_pc = \"0x{:x}\"", reg.first_pc);
        let _w = writeln!(out, "first_was_write = {}", reg.first_was_write);
        let _w = writeln!(out, "reads = {}", reg.reads);
        let _w = writeln!(out, "writes = {}", reg.writes);
        let _w = writeln!(out, "rationale = {}", toml_quote(&reg.rationale));
        write_model_toml(&mut out, &reg.model);
    }
    out
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

fn write_model_toml(out: &mut String, model: &MmioModel) {
    match model {
        MmioModel::Zero => {
            let _w = writeln!(out, "model = \"zero\"");
        }
        MmioModel::Constant(v) => {
            let _w = writeln!(out, "model = \"constant\"");
            let _w = writeln!(out, "value = \"0x{v:x}\"");
        }
        MmioModel::Toggle { initial, mask } => {
            let _w = writeln!(out, "model = \"toggle\"");
            let _w = writeln!(out, "initial = \"0x{initial:x}\"");
            let _w = writeln!(out, "mask = \"0x{mask:x}\"");
        }
        MmioModel::Counter { initial, step } => {
            let _w = writeln!(out, "model = \"counter\"");
            let _w = writeln!(out, "initial = \"0x{initial:x}\"");
            let _w = writeln!(out, "step = \"0x{step:x}\"");
        }
        MmioModel::StatusReady { mask, delay_reads } => {
            let _w = writeln!(out, "model = \"status_ready\"");
            let _w = writeln!(out, "mask = \"0x{mask:x}\"");
            let _w = writeln!(out, "delay_reads = {delay_reads}");
        }
        MmioModel::Fifo { items, repeat } => {
            let _w = writeln!(out, "model = \"fifo\"");
            let list: Vec<String> = items.iter().map(|v| format!("\"0x{v:x}\"")).collect();
            let _w = writeln!(out, "items = [{}]", list.join(", "));
            let _w = writeln!(out, "repeat = {repeat}");
        }
        MmioModel::FuzzFed { data } => {
            let _w = writeln!(out, "model = \"fuzz_fed\"");
            let _w = writeln!(out, "data_hex = \"{}\"", encode_hex(data));
        }
    }
}

pub(crate) fn parse_profile_toml(raw: &str) -> Result<RehostProfile, AgentError> {
    let mut header: BTreeMap<String, String> = BTreeMap::new();
    let mut reg_blocks: Vec<BTreeMap<String, String>> = Vec::new();
    let mut in_reg = false;

    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "[[register]]" {
            in_reg = true;
            reg_blocks.push(BTreeMap::new());
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            return Err(AgentError::InvalidArgument(format!(
                "invalid TOML line {}: `{trimmed}`",
                idx + 1
            )));
        };
        let key = k.trim().to_string();
        let val = v.trim().to_string();
        if in_reg {
            if let Some(cur) = reg_blocks.last_mut() {
                let _prev = cur.insert(key, val);
            }
        } else {
            let _prev = header.insert(key, val);
        }
    }

    let version_raw = req_u64(&header, "version")?;
    let version = u32::try_from(version_raw).map_err(|_e| {
        AgentError::InvalidArgument(format!(
            "rehost profile version out of range: {version_raw}"
        ))
    })?;
    if version != REHOST_PROFILE_VERSION {
        return Err(AgentError::InvalidArgument(format!(
            "unsupported rehost profile version {version}"
        )));
    }
    let board = header.get("board").map(|s| toml_unquote(s)).transpose()?;
    let arch = toml_unquote(req_raw(&header, "arch")?)?;
    let endian = toml_unquote(req_raw(&header, "endian")?)?;
    let entry = req_u64(&header, "entry")?;
    let load_addr = req_u64(&header, "load_addr")?;
    let uart_base = header
        .get("uart_base")
        .map(|s| parse_toml_u64(s))
        .transpose()?;

    let mut registers = BTreeMap::new();
    for blk in reg_blocks {
        let base = req_u64(&blk, "base")?;
        if registers.contains_key(&base) {
            return Err(AgentError::InvalidArgument(format!(
                "duplicate TOML register base 0x{base:x}"
            )));
        }
        let size = req_u64(&blk, "size")?;
        if size == 0 {
            return Err(AgentError::InvalidArgument(format!(
                "TOML register 0x{base:x} must have size > 0"
            )));
        }
        let name = toml_unquote(req_raw(&blk, "name")?)?;
        let first_pc = blk
            .get("first_pc")
            .map(|s| parse_toml_u64(s))
            .transpose()?
            .unwrap_or(0);
        let first_was_write = blk
            .get("first_was_write")
            .map(|s| parse_toml_bool("first_was_write", s))
            .transpose()?
            .unwrap_or(false);
        let reads = blk
            .get("reads")
            .map(|s| parse_toml_u64(s))
            .transpose()?
            .unwrap_or(0);
        let writes = blk
            .get("writes")
            .map(|s| parse_toml_u64(s))
            .transpose()?
            .unwrap_or(0);
        let rationale = blk
            .get("rationale")
            .map(|s| toml_unquote(s))
            .transpose()?
            .unwrap_or_default();
        let kind = toml_unquote(req_raw(&blk, "model")?)?;
        let model = match kind.as_str() {
            "zero" => MmioModel::Zero,
            "constant" => MmioModel::Constant(req_u64(&blk, "value")?),
            "toggle" => MmioModel::Toggle {
                initial: req_u64(&blk, "initial")?,
                mask: req_u64(&blk, "mask")?,
            },
            "counter" => MmioModel::Counter {
                initial: req_u64(&blk, "initial")?,
                step: req_u64(&blk, "step")?,
            },
            "status_ready" => {
                let delay_raw = req_u64(&blk, "delay_reads")?;
                let delay_reads = u32::try_from(delay_raw).map_err(|_e| {
                    AgentError::InvalidArgument(format!(
                        "TOML status_ready delay_reads out of range: {delay_raw}"
                    ))
                })?;
                MmioModel::StatusReady {
                    mask: req_u64(&blk, "mask")?,
                    delay_reads,
                }
            }
            "fifo" => {
                let raw_items = req_raw(&blk, "items")?;
                let inner = raw_items
                    .strip_prefix('[')
                    .and_then(|s| s.strip_suffix(']'))
                    .ok_or_else(|| {
                        AgentError::InvalidArgument("TOML fifo `items` must be `[...]`".to_string())
                    })?;
                let mut items = Vec::new();
                for part in inner.split(',') {
                    let p = part.trim();
                    if !p.is_empty() {
                        items.push(parse_toml_u64(p)?);
                    }
                }
                let repeat = blk
                    .get("repeat")
                    .map(|s| parse_toml_bool("repeat", s))
                    .transpose()?
                    .unwrap_or(false);
                MmioModel::Fifo { items, repeat }
            }
            "fuzz_fed" => {
                let hex = toml_unquote(req_raw(&blk, "data_hex")?)?;
                let data = decode_hex(&hex)?;
                MmioModel::FuzzFed { data }
            }
            other => {
                return Err(AgentError::InvalidArgument(format!(
                    "unknown TOML MMIO model `{other}`"
                )));
            }
        };
        let _prev = registers.insert(
            base,
            RehostRegisterModel {
                base,
                size,
                name,
                model,
                first_pc,
                first_was_write,
                reads,
                writes,
                rationale,
            },
        );
    }

    Ok(RehostProfile {
        version,
        board,
        arch,
        endian,
        entry,
        load_addr,
        uart_base,
        registers,
    })
}

fn req_raw<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str, AgentError> {
    map.get(key)
        .map(String::as_str)
        .ok_or_else(|| AgentError::InvalidArgument(format!("missing required TOML field `{key}`")))
}

fn req_u64(map: &BTreeMap<String, String>, key: &str) -> Result<u64, AgentError> {
    parse_toml_u64(req_raw(map, key)?)
}

fn parse_toml_bool(key: &str, raw: &str) -> Result<bool, AgentError> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(AgentError::InvalidArgument(format!(
            "invalid TOML boolean `{other}` for `{key}` (expected `true` or `false`)"
        ))),
    }
}

fn parse_toml_u64(raw: &str) -> Result<u64, AgentError> {
    let unq = if raw.starts_with('"') {
        toml_unquote(raw)?
    } else {
        raw.trim().to_string()
    };
    let clean = unq.replace('_', "");
    if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16)
            .map_err(|e| AgentError::InvalidArgument(format!("invalid hex `{raw}`: {e}")))
    } else {
        clean
            .parse::<u64>()
            .map_err(|e| AgentError::InvalidArgument(format!("invalid u64 `{raw}`: {e}")))
    }
}

fn toml_unquote(raw: &str) -> Result<String, AgentError> {
    let s = raw.trim();
    let inner = s
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .ok_or_else(|| AgentError::InvalidArgument(format!("expected quoted TOML string `{s}`")))?;
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(AgentError::InvalidArgument(format!(
                        "unsupported TOML escape `\\{other}`"
                    )));
                }
                None => {
                    return Err(AgentError::InvalidArgument(
                        "unterminated TOML escape".to_string(),
                    ));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}
