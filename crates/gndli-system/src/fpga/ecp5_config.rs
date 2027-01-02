//! Clean-room parser for Lattice ECP5 textual `.config` files (such as `ecpunpack` output).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::FpgaError;

const DIRECTIVE_DEVICE: &str = ".device";
const DIRECTIVE_COMMENT: &str = ".comment";
const DIRECTIVE_TILE: &str = ".tile";
const DIRECTIVE_BRAM_INIT: &str = ".bram_init";
const PREFIX_ENUM: &str = "enum:";
const PREFIX_ARC: &str = "arc:";
const PREFIX_WORD: &str = "word:";
const PREFIX_UNKNOWN: &str = "unknown:";

/// Single directed routing arc (`sink <- source`) inside an [`Ecp5TileConfig`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5Arc {
    /// Destination (sink) wire identifier.
    pub sink: String,
    /// Origin (source) wire identifier.
    pub source: String,
}

/// Configuration entries decoded for a single ECP5 tile.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5TileConfig {
    /// Tile type suffix (portion after `:`, empty if absent).
    pub tile_type: String,
    /// Enumerated configuration settings (`enum: <key> <value>`).
    pub enums: BTreeMap<String, String>,
    /// Active routing arcs (`arc: <sink> <source>`).
    pub arcs: Vec<Ecp5Arc>,
    /// Bit-vector settings (`word: <key> <bits>`).
    pub words: BTreeMap<String, String>,
    /// Unrecognized configuration fuse coordinates (`unknown: <coord>`).
    pub unknowns: Vec<String>,
}

/// Parsed representation of a textual ECP5 `.config` image.
// PUBLIC-SDK: exported by `gndli_system::fpga` for textual ECP5 config inspection.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ecp5Config {
    /// Target device name from `.device <name>`.
    pub device: String,
    /// Comment strings collected from `.comment ...` lines.
    pub comments: Vec<String>,
    /// Tiles keyed by their full header identifier (for example `"CIB_R10C10:CIB_DSP"`).
    pub tiles: BTreeMap<String, Ecp5TileConfig>,
    /// Embedded block RAM initialization data keyed by block ID (9-bit words in `u16`).
    pub bram_inits: BTreeMap<u32, Vec<u16>>,
}

enum ActiveSection {
    None,
    Tile(String),
    BramInit(u32),
}

impl Ecp5Config {
    /// Parse a textual ECP5 `.config` document.
    pub fn parse(text: &str) -> Result<Self, FpgaError> {
        let mut cfg = Self::default();
        let mut section = ActiveSection::None;

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.starts_with('.') {
                section = parse_directive(&mut cfg, line, line_no)?;
                continue;
            }
            match &section {
                ActiveSection::None => {
                    return Err(FpgaError::ConfigParse {
                        line: line_no,
                        detail: format!("unexpected entry outside any section: `{line}`"),
                    });
                }
                ActiveSection::Tile(tile_name) => {
                    let tile = cfg.tiles.entry(tile_name.clone()).or_default();
                    parse_tile_entry(tile, line, line_no)?;
                }
                ActiveSection::BramInit(bram_id) => {
                    let words = cfg.bram_inits.entry(*bram_id).or_default();
                    parse_bram_words(words, line, line_no)?;
                }
            }
        }
        Ok(cfg)
    }

    /// Look up an `enum:` setting for `tile` and `key`.
    ///
    /// Matches either the full tile identifier (e.g. `"PLC2_R10C10:PLC2"`) or, when `tile`
    /// contains no `:`, the first tile whose prefix before `:` equals `tile`.
    #[must_use]
    pub fn tile_enum(&self, tile: &str, key: &str) -> Option<&str> {
        self.find_tile(tile)?.enums.get(key).map(String::as_str)
    }

    /// Look up a `word:` setting for `tile` and `key`.
    #[must_use]
    pub fn tile_word(&self, tile: &str, key: &str) -> Option<&str> {
        self.find_tile(tile)?.words.get(key).map(String::as_str)
    }

    /// Borrow a tile configuration by full name or prefix before `:`.
    #[must_use]
    pub fn find_tile(&self, tile: &str) -> Option<&Ecp5TileConfig> {
        if let Some(found) = self.tiles.get(tile) {
            return Some(found);
        }
        if !tile.contains(':') {
            for (name, cfg) in &self.tiles {
                if let Some((prefix, _suffix)) = name.split_once(':')
                    && prefix == tile
                {
                    return Some(cfg);
                }
            }
        }
        None
    }
}

fn parse_directive(
    cfg: &mut Ecp5Config,
    line: &str,
    line_no: usize,
) -> Result<ActiveSection, FpgaError> {
    let mut parts = line.splitn(2, char::is_whitespace);
    let directive = parts.next().unwrap_or_default();
    let rest = parts.next().map(str::trim).unwrap_or_default();
    match directive {
        DIRECTIVE_DEVICE => {
            if rest.is_empty() {
                return Err(cfg_err(line_no, "`.device` requires a device name"));
            }
            cfg.device = rest.to_string();
            Ok(ActiveSection::None)
        }
        DIRECTIVE_COMMENT => {
            cfg.comments.push(rest.to_string());
            Ok(ActiveSection::None)
        }
        DIRECTIVE_TILE => {
            if rest.is_empty() {
                return Err(cfg_err(line_no, "`.tile` requires a tile identifier"));
            }
            let tile_type = rest
                .split_once(':')
                .map(|(_name, ty)| ty.to_string())
                .unwrap_or_default();
            let entry = cfg.tiles.entry(rest.to_string()).or_default();
            if entry.tile_type.is_empty() {
                entry.tile_type = tile_type;
            }
            Ok(ActiveSection::Tile(rest.to_string()))
        }
        DIRECTIVE_BRAM_INIT => {
            let id = rest.parse::<u32>().map_err(|err| {
                cfg_err(line_no, format!("invalid `.bram_init` ID `{rest}`: {err}"))
            })?;
            let _entry = cfg.bram_inits.entry(id).or_default();
            Ok(ActiveSection::BramInit(id))
        }
        other => Err(cfg_err(line_no, format!("unknown directive `{other}`"))),
    }
}

fn parse_tile_entry(
    tile: &mut Ecp5TileConfig,
    line: &str,
    line_no: usize,
) -> Result<(), FpgaError> {
    if let Some(rest) = line.strip_prefix(PREFIX_ENUM) {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let key = parts.next().unwrap_or_default();
        let val = parts.next().map(str::trim).unwrap_or_default();
        if key.is_empty() || val.is_empty() {
            return Err(cfg_err(line_no, "malformed `enum:` entry"));
        }
        let _prev = tile.enums.insert(key.to_string(), val.to_string());
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix(PREFIX_ARC) {
        let mut parts = rest.split_whitespace();
        let sink = parts.next().unwrap_or_default();
        let source = parts.next().unwrap_or_default();
        if sink.is_empty() || source.is_empty() || parts.next().is_some() {
            return Err(cfg_err(line_no, "malformed `arc:` entry"));
        }
        tile.arcs.push(Ecp5Arc {
            sink: sink.to_string(),
            source: source.to_string(),
        });
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix(PREFIX_WORD) {
        let mut parts = rest.trim().splitn(2, char::is_whitespace);
        let key = parts.next().unwrap_or_default();
        let val = parts.next().map(str::trim).unwrap_or_default();
        if key.is_empty() || val.is_empty() {
            return Err(cfg_err(line_no, "malformed `word:` entry"));
        }
        let _prev = tile.words.insert(key.to_string(), val.to_string());
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix(PREFIX_UNKNOWN) {
        let token = rest.trim();
        if token.is_empty() {
            return Err(cfg_err(line_no, "malformed `unknown:` entry"));
        }
        tile.unknowns.push(token.to_string());
        return Ok(());
    }
    Err(cfg_err(
        line_no,
        format!("unrecognized tile entry `{line}`"),
    ))
}

fn parse_bram_words(out: &mut Vec<u16>, line: &str, line_no: usize) -> Result<(), FpgaError> {
    for token in line.split_whitespace() {
        let word = u16::from_str_radix(token, 16).map_err(|err| {
            cfg_err(
                line_no,
                format!("invalid hex word `{token}` in `.bram_init`: {err}"),
            )
        })?;
        out.push(word);
    }
    Ok(())
}

fn cfg_err(line: usize, detail: impl Into<String>) -> FpgaError {
    FpgaError::ConfigParse {
        line,
        detail: detail.into(),
    }
}
