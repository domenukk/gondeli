// SPDX-License-Identifier: MIT OR Apache-2.0
//! Agent-layer composable [`AgentTransformStage`] pipeline extending Layer-0
//! [`gndli_loader::PayloadTransform`] with bounded [`EmulateUnpackConfig`] and optional
//! `#[cfg(feature = "lua")]` `LuaTransformConfig` stages.
//!
//! Both `EmulateUnpack` and `Lua` stages are **strictly rejected** under [`SandboxMode::Secure`].
//! All intermediate and output buffers are capped at [`MAX_TRANSFORM_BYTES`].

use std::collections::BTreeMap;
#[cfg(all(feature = "lua", not(target_arch = "wasm32")))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Endianness};
use gndli_emu::{EmuExit, Emulator, PAGE_MASK, PAGE_SIZE, PagePerm};
use gndli_loader::{
    LoadOptions, LoadRecipe, LoadReport, MAX_TRANSFORM_BYTES, PayloadTransform, apply_transform,
    load_bytes, load_from_recipe,
};
use gndli_sleigh::CompiledIsa;
use serde::{Deserialize, Serialize};

use crate::codec::{decode_hex, parse_address, parse_arch, parse_endian};
use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::sandbox::SandboxMode;
use crate::session::{ProjectSession, SessionInner};

/// Default per-stage emulation step cap for [`EmulateUnpackConfig`].
pub const DEFAULT_EMULATE_UNPACK_STEPS: u64 = 100_000;

/// Hard upper bound on retired instructions during a single [`EmulateUnpackConfig`] stage.
pub const MAX_EMULATE_UNPACK_STEPS: u64 = 2_000_000;

const UNPACK_STACK_SIZE: u64 = 64 * 1024;
const DEFAULT_UNPACK_STACK_TOP: u64 = 0x7fff_0000;

/// Configuration for a bounded emulation-based payload unpacker stage.
///
/// Maps the incoming stage payload at `load_addr`, runs Tier-0 emulation (zero RWX) starting at
/// `entry` for at most `max_steps` instructions (halting early on any address in `stop_at` or on
/// normal emulator exit), and extracts `out_len` bytes starting at `out_addr` from `SoftMmu`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmulateUnpackConfig {
    /// Target architecture used to select or validate the [`CompiledIsa`].
    pub arch: ArchId,
    /// Optional byte order override (defaults to architecture default).
    #[serde(default)]
    pub endian: Option<Endianness>,
    /// Guest virtual address where input payload bytes are written.
    pub load_addr: u64,
    /// Initial guest program counter (defaults to `load_addr` when constructing manually).
    pub entry: u64,
    /// Guest virtual address where unpacked output bytes are read back from `SoftMmu`.
    pub out_addr: u64,
    /// Exact number of unpacked bytes to read from `out_addr` (`1..=MAX_TRANSFORM_BYTES`).
    pub out_len: usize,
    /// Maximum instructions to retire (`1..=MAX_EMULATE_UNPACK_STEPS`).
    #[serde(default = "default_unpack_steps")]
    pub max_steps: u64,
    /// Optional initial register overrides (`name -> value`).
    #[serde(default)]
    pub regs: BTreeMap<String, u128>,
    /// Optional breakpoint addresses that terminate unpacking cleanly when reached.
    #[serde(default)]
    pub stop_at: Vec<u64>,
    /// Optional stack-top address for mapping a 64 KiB scratch stack (when non-overlapping).
    #[serde(default)]
    pub stack_top: Option<u64>,
}

const fn default_unpack_steps() -> u64 {
    DEFAULT_EMULATE_UNPACK_STEPS
}

/// Configuration for an optional sandboxed Lua 5.4 payload transform stage (`function transform(bytes)`).
#[cfg(feature = "lua")]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaTransformConfig {
    /// Inline Lua source defining `function transform(bytes)`.
    #[serde(default)]
    pub source: Option<String>,
    /// Host path to a non-symlink UTF-8 Lua script defining `function transform(bytes)`.
    #[cfg(not(target_arch = "wasm32"))]
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// Maximum permitted output byte length (clamped to [`crate::lua_bridge::MAX_TRANSFORM_BYTES`], `64 MiB`).
    #[serde(default = "default_lua_out_bytes")]
    pub max_output_bytes: usize,
    /// Per-call Lua instruction/backedge fuel cap.
    #[serde(default = "default_lua_fuel")]
    pub max_fuel: u64,
}

#[cfg(feature = "lua")]
const fn default_lua_out_bytes() -> usize {
    crate::lua_bridge::MAX_TRANSFORM_BYTES
}

#[cfg(feature = "lua")]
const fn default_lua_fuel() -> u64 {
    crate::lua_bridge::DEFAULT_LUA_FUEL
}

/// Single stage in an agent-layer payload decoding pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum AgentTransformStage {
    /// Pure Layer-0 deterministic container/codec transform (`gndli-loader`).
    Loader(PayloadTransform),
    /// Bounded Tier-0 emulation unpacker (strictly forbidden under [`SandboxMode::Secure`]).
    EmulateUnpack(EmulateUnpackConfig),
    /// Sandboxed Lua 5.4 transform stage (strictly forbidden under [`SandboxMode::Secure`]).
    #[cfg(feature = "lua")]
    Lua(LuaTransformConfig),
}

/// Outcome returned by [`apply_agent_transform_chain`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransformChainReport {
    /// Final decoded payload bytes after all stages completed.
    pub bytes: Vec<u8>,
    /// Number of stages executed.
    pub stages_applied: usize,
    /// Cumulative instructions retired across all `EmulateUnpack` stages.
    pub emulate_steps: u64,
}

/// Parse a named transform stage from `(name, key, params)` (used by `StewardBarrier` fixups).
pub fn parse_agent_transform(
    name: &str,
    key: &[u8],
    params: &BTreeMap<String, String>,
    default_max_bytes: usize,
) -> Result<AgentTransformStage, AgentError> {
    let max_bytes = match params.get("max_bytes") {
        Some(s) => s
            .parse::<usize>()
            .map_err(|e| AgentError::InvalidArgument(format!("invalid max_bytes `{s}`: {e}")))?
            .min(MAX_TRANSFORM_BYTES),
        None => default_max_bytes.min(MAX_TRANSFORM_BYTES),
    };
    match name.trim().to_ascii_lowercase().as_str() {
        "xor" => {
            let key_bytes = if !key.is_empty() {
                key.to_vec()
            } else if let Some(kh) = params.get("key_hex") {
                decode_hex(kh)?
            } else {
                return Err(AgentError::InvalidArgument(
                    "xor transform requires a non-empty `key`".to_string(),
                ));
            };
            Ok(AgentTransformStage::Loader(PayloadTransform::XorDecode(
                key_bytes,
            )))
        }
        "zlib" => Ok(AgentTransformStage::Loader(PayloadTransform::ZlibInflate {
            max_bytes,
        })),
        "gzip" | "gz" => Ok(AgentTransformStage::Loader(PayloadTransform::GzipInflate {
            max_bytes,
        })),
        "upx" => Ok(AgentTransformStage::Loader(PayloadTransform::UpxUnpack)),
        "slice" => {
            let offset = params
                .get("offset")
                .ok_or_else(|| AgentError::InvalidArgument("slice requires `offset`".to_string()))?
                .parse::<usize>()
                .map_err(|e| AgentError::InvalidArgument(format!("invalid slice offset: {e}")))?;
            let len = params
                .get("len")
                .ok_or_else(|| AgentError::InvalidArgument("slice requires `len`".to_string()))?
                .parse::<usize>()
                .map_err(|e| AgentError::InvalidArgument(format!("invalid slice len: {e}")))?;
            Ok(AgentTransformStage::Loader(PayloadTransform::Slice {
                offset,
                len,
            }))
        }
        "ihex" => Ok(AgentTransformStage::Loader(PayloadTransform::IhexDecode)),
        "srec" => Ok(AgentTransformStage::Loader(PayloadTransform::SrecDecode)),
        "uf2" => Ok(AgentTransformStage::Loader(PayloadTransform::Uf2Decode)),
        "uimage" => Ok(AgentTransformStage::Loader(PayloadTransform::UimageStrip)),
        "esp_idf" | "esp-idf" => Ok(AgentTransformStage::Loader(PayloadTransform::EspIdfExtract)),
        "fit" => Ok(AgentTransformStage::Loader(PayloadTransform::FitExtract {
            image_name: params.get("image_name").cloned(),
        })),
        "emulate_unpack" | "emulate-unpack" | "emulate" => Ok(AgentTransformStage::EmulateUnpack(
            parse_emulate_params(params, max_bytes)?,
        )),
        #[cfg(feature = "lua")]
        "lua" | "lua_transform" | "lua-transform" => {
            let source = params.get("source").cloned();
            #[cfg(not(target_arch = "wasm32"))]
            let path = params.get("path").map(PathBuf::from);
            let max_fuel = match params.get("max_fuel") {
                Some(s) => s.parse::<u64>().map_err(|e| {
                    AgentError::InvalidArgument(format!("invalid lua max_fuel `{s}`: {e}"))
                })?,
                None => crate::lua_bridge::DEFAULT_LUA_FUEL,
            };
            Ok(AgentTransformStage::Lua(LuaTransformConfig {
                source,
                #[cfg(not(target_arch = "wasm32"))]
                path,
                max_output_bytes: max_bytes.min(crate::lua_bridge::MAX_TRANSFORM_BYTES),
                max_fuel,
            }))
        }
        #[cfg(not(feature = "lua"))]
        "lua" | "lua_transform" | "lua-transform" => Err(AgentError::Unsupported(
            "Lua payload transform requires building `gndli-agent` with `--features lua`"
                .to_string(),
        )),
        other => Err(AgentError::InvalidArgument(format!(
            "unsupported PayloadTransform `{other}`"
        ))),
    }
}

/// Maximum stages accepted by [`parse_transform_chain`] (CLI `--transform` repetitions).
pub const MAX_TRANSFORM_CHAIN_STAGES: usize = 16;

/// Separator between a stage name and its argument in [`parse_transform_spec`] (`NAME:ARG`).
const TRANSFORM_SPEC_NAME_SEP: char = ':';
/// Separator between `key=value` parameters in a stage argument.
const TRANSFORM_SPEC_PARAM_SEP: char = ',';
/// Separator between a parameter key and its value.
const TRANSFORM_SPEC_KV_SEP: char = '=';

/// Parse one transform stage spec `NAME[:ARG]` (e.g. `zlib`, `xor:5a3c`,
/// `slice:offset=16,len=256`, `fit:image_name=kernel`).
///
/// `ARG` is a comma-separated `key=value` list forwarded to [`parse_agent_transform`]; as a
/// shorthand, `xor` accepts a bare hex key (`key_hex`) and `fit` a bare image name.
pub fn parse_transform_spec(spec: &str) -> Result<AgentTransformStage, AgentError> {
    let mut parts = spec.trim().splitn(2, TRANSFORM_SPEC_NAME_SEP);
    let name = parts.next().map(str::trim).unwrap_or_default();
    if name.is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "empty transform stage name in `{spec}` (expected NAME[:ARG])"
        )));
    }
    let mut params: BTreeMap<String, String> = BTreeMap::new();
    if let Some(arg) = parts.next().map(str::trim).filter(|a| !a.is_empty()) {
        if arg.contains(TRANSFORM_SPEC_KV_SEP) {
            for pair in arg.split(TRANSFORM_SPEC_PARAM_SEP) {
                let mut kv = pair.splitn(2, TRANSFORM_SPEC_KV_SEP);
                let key = kv.next().map(str::trim).unwrap_or_default();
                let value = kv.next().map(str::trim).ok_or_else(|| {
                    AgentError::InvalidArgument(format!(
                        "transform parameter `{pair}` in `{spec}` must be key=value"
                    ))
                })?;
                if key.is_empty() {
                    return Err(AgentError::InvalidArgument(format!(
                        "empty transform parameter key in `{spec}`"
                    )));
                }
                if params.insert(key.to_string(), value.to_string()).is_some() {
                    return Err(AgentError::InvalidArgument(format!(
                        "duplicate transform parameter `{key}` in `{spec}`"
                    )));
                }
            }
        } else {
            let primary = match name.to_ascii_lowercase().as_str() {
                "xor" => "key_hex",
                "fit" => "image_name",
                other => {
                    return Err(AgentError::InvalidArgument(format!(
                        "transform stage `{other}` takes key=value parameters (got `{arg}`)"
                    )));
                }
            };
            let _prev = params.insert(primary.to_string(), arg.to_string());
        }
    }
    parse_agent_transform(name, &[], &params, MAX_TRANSFORM_BYTES)
}

/// Parse an ordered chain of stage specs via [`parse_transform_spec`], rejecting empty chains
/// and chains longer than [`MAX_TRANSFORM_CHAIN_STAGES`].
pub fn parse_transform_chain<S: AsRef<str>>(
    specs: &[S],
) -> Result<Vec<AgentTransformStage>, AgentError> {
    if specs.is_empty() || specs.len() > MAX_TRANSFORM_CHAIN_STAGES {
        return Err(AgentError::InvalidArgument(format!(
            "transform chain must contain 1..={MAX_TRANSFORM_CHAIN_STAGES} stages (got {})",
            specs.len()
        )));
    }
    specs
        .iter()
        .map(|s| parse_transform_spec(s.as_ref()))
        .collect()
}

fn parse_emulate_params(
    params: &BTreeMap<String, String>,
    max_bytes: usize,
) -> Result<EmulateUnpackConfig, AgentError> {
    let arch_raw = params
        .get("arch")
        .ok_or_else(|| AgentError::InvalidArgument("emulate_unpack requires `arch`".to_string()))?;
    let arch = parse_arch(arch_raw)?;
    let endian = match params.get("endian") {
        Some(e) => Some(parse_endian(e)?),
        None => None,
    };
    let load_addr = match params.get("load_addr") {
        Some(s) => parse_address(s)?,
        None => 0x1000,
    };
    let entry = match params.get("entry") {
        Some(s) => parse_address(s)?,
        None => load_addr,
    };
    let out_addr = params
        .get("out_addr")
        .ok_or_else(|| {
            AgentError::InvalidArgument("emulate_unpack requires `out_addr`".to_string())
        })
        .and_then(|s| parse_address(s))?;
    let out_len = params
        .get("out_len")
        .ok_or_else(|| {
            AgentError::InvalidArgument("emulate_unpack requires `out_len`".to_string())
        })?
        .parse::<usize>()
        .map_err(|e| AgentError::InvalidArgument(format!("invalid out_len: {e}")))?;
    if out_len == 0 || out_len > max_bytes.min(MAX_TRANSFORM_BYTES) {
        return Err(AgentError::InvalidArgument(format!(
            "emulate_unpack out_len {out_len} must be in 1..={}",
            max_bytes.min(MAX_TRANSFORM_BYTES)
        )));
    }
    let max_steps = match params.get("max_steps") {
        Some(s) => s
            .parse::<u64>()
            .map_err(|e| AgentError::InvalidArgument(format!("invalid max_steps: {e}")))?
            .clamp(1, MAX_EMULATE_UNPACK_STEPS),
        None => DEFAULT_EMULATE_UNPACK_STEPS,
    };
    let mut stop_at = Vec::new();
    if let Some(stops) = params.get("stop_at") {
        for tok in stops.split(',') {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                stop_at.push(parse_address(trimmed)?);
            }
        }
    }
    let stack_top = match params.get("stack_top") {
        Some(s) => Some(parse_address(s)?),
        None => None,
    };
    Ok(EmulateUnpackConfig {
        arch,
        endian,
        load_addr,
        entry,
        out_addr,
        out_len,
        max_steps,
        regs: BTreeMap::new(),
        stop_at,
        stack_top,
    })
}

fn reject_if_secure(sandbox: SandboxMode, stage_name: &str) -> Result<(), AgentError> {
    if sandbox.is_secure() {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}payload transform `{stage_name}` is strictly forbidden in --secure mode"
        )));
    }
    Ok(())
}

/// Apply an ordered sequence of [`AgentTransformStage`]s to `input`, using `resolve_isa` only
/// when an [`AgentTransformStage::EmulateUnpack`] stage is encountered.
pub fn apply_agent_transform_chain<F>(
    input: &[u8],
    stages: &[AgentTransformStage],
    sandbox: SandboxMode,
    mut resolve_isa: F,
) -> Result<TransformChainReport, AgentError>
where
    F: FnMut(ArchId, Endianness) -> Result<Arc<CompiledIsa>, AgentError>,
{
    if input.len() > MAX_TRANSFORM_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "input payload exceeds MAX_TRANSFORM_BYTES ({MAX_TRANSFORM_BYTES})"
        )));
    }
    let mut current = input.to_vec();
    let mut emulate_steps = 0u64;
    for stage in stages {
        current = match stage {
            AgentTransformStage::Loader(inner) => apply_transform(&current, inner)?,
            AgentTransformStage::EmulateUnpack(cfg) => {
                reject_if_secure(sandbox, "emulate_unpack")?;
                let endian = cfg
                    .endian
                    .or_else(|| cfg.arch.default_endianness())
                    .unwrap_or(Endianness::Little);
                let isa = resolve_isa(cfg.arch, endian)?;
                let (out, steps) = run_emulate_unpack(&current, cfg, isa)?;
                emulate_steps = emulate_steps.saturating_add(steps);
                out
            }
            #[cfg(feature = "lua")]
            AgentTransformStage::Lua(cfg) => {
                reject_if_secure(sandbox, "lua")?;
                run_lua_transform(&current, cfg, sandbox)?
            }
        };
        if current.len() > MAX_TRANSFORM_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "transform output exceeds MAX_TRANSFORM_BYTES ({MAX_TRANSFORM_BYTES})"
            )));
        }
    }
    Ok(TransformChainReport {
        bytes: current,
        stages_applied: stages.len(),
        emulate_steps,
    })
}

fn page_span(start: u64, len: u64) -> Result<(u64, u64), AgentError> {
    let end = start.checked_add(len.max(1)).ok_or_else(|| {
        AgentError::InvalidArgument(format!("emulate_unpack range overflow at {start:#x}"))
    })?;
    let p_start = start & !PAGE_MASK;
    let p_end = end
        .div_ceil(PAGE_SIZE as u64)
        .checked_mul(PAGE_SIZE as u64)
        .ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "emulate_unpack page-aligned end overflow at {start:#x}"
            ))
        })?;
    let p_len = p_end.saturating_sub(p_start).max(PAGE_SIZE as u64);
    Ok((p_start, p_len))
}

fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

fn map_rwx_pages(
    emu: &mut Emulator,
    space: gndli_core::AddressSpaceId,
    p_start: u64,
    p_len: u64,
) -> Result<(), AgentError> {
    let step = PAGE_SIZE as u64;
    let mut cur = p_start;
    let end = p_start.saturating_add(p_len);
    while cur < end {
        let addr = Address::new(space, cur);
        let pfn = cur / step;
        if emu.mmu_mut().page_perm_slice(space, pfn).is_none() {
            emu.mmu_mut()
                .map_range(addr, step, PagePerm::RWX | PagePerm::INIT)
                .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        }
        cur = cur.saturating_add(step);
    }
    Ok(())
}

fn run_emulate_unpack(
    input: &[u8],
    cfg: &EmulateUnpackConfig,
    isa: Arc<CompiledIsa>,
) -> Result<(Vec<u8>, u64), AgentError> {
    if cfg.out_len == 0 || cfg.out_len > MAX_TRANSFORM_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "emulate_unpack out_len {} must be in 1..={MAX_TRANSFORM_BYTES}",
            cfg.out_len
        )));
    }
    if cfg.max_steps == 0 || cfg.max_steps > MAX_EMULATE_UNPACK_STEPS {
        return Err(AgentError::InvalidArgument(format!(
            "emulate_unpack max_steps {} must be in 1..={MAX_EMULATE_UNPACK_STEPS}",
            cfg.max_steps
        )));
    }
    let in_len = input.len() as u64;
    let out_len = cfg.out_len as u64;
    let (in_pstart, in_plen) = page_span(cfg.load_addr, in_len)?;
    let (out_pstart, out_plen) = page_span(cfg.out_addr, out_len)?;

    let space = DEFAULT_RAM_SPACE;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    map_rwx_pages(&mut emu, space, in_pstart, in_plen)?;
    map_rwx_pages(&mut emu, space, out_pstart, out_plen)?;

    if !input.is_empty() {
        emu.mmu_mut()
            .write_bytes_raw(Address::new(space, cfg.load_addr), input, true)
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
    }

    let stack_top = cfg.stack_top.unwrap_or(DEFAULT_UNPACK_STACK_TOP);
    let stack_base = stack_top.saturating_sub(UNPACK_STACK_SIZE);
    let aligned_stack_base = stack_base & !PAGE_MASK;
    if stack_top > UNPACK_STACK_SIZE
        && !ranges_overlap(aligned_stack_base, UNPACK_STACK_SIZE, in_pstart, in_plen)
        && !ranges_overlap(aligned_stack_base, UNPACK_STACK_SIZE, out_pstart, out_plen)
    {
        emu.mmu_mut()
            .map_range(
                Address::new(space, aligned_stack_base),
                UNPACK_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        if let Some(sp) = isa.info().stack_pointer.clone() {
            let _set = emu.set_reg(&sp, u128::from(stack_top - 16));
        }
    }

    for (reg, &val) in &cfg.regs {
        emu.set_reg(reg, val)?;
    }
    for &bp in &cfg.stop_at {
        emu.add_breakpoint(Address::new(space, bp));
    }
    emu.set_pc(Address::new(space, cfg.entry));
    let exit = emu.run(cfg.max_steps);
    let steps = emu.cpu_mut().icount;
    let ok_exit = match &exit {
        EmuExit::Halted | EmuExit::Breakpoint(_) | EmuExit::SyscallExit(_) => true,
        EmuExit::StepLimit => cfg.stop_at.is_empty(),
        _ => false,
    };
    if !ok_exit {
        return Err(AgentError::InvalidArgument(format!(
            "emulate_unpack did not finish cleanly after {steps} step(s): {exit}"
        )));
    }

    let mut out = vec![0u8; cfg.out_len];
    emu.mmu_mut()
        .read_bytes_ro(Address::new(space, cfg.out_addr), &mut out)
        .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
    Ok((out, steps))
}

#[cfg(feature = "lua")]
fn run_lua_transform(
    input: &[u8],
    cfg: &LuaTransformConfig,
    sandbox: SandboxMode,
) -> Result<Vec<u8>, AgentError> {
    use crate::lua_bridge::{
        LuaPayloadTransform, MAX_LUA_SCRIPT_BYTES, MAX_TRANSFORM_BYTES as LUA_MAX_TRANSFORM_BYTES,
        apply_lua_transform_chain, lua_config_with_fuel, map_lua_error,
    };

    reject_if_secure(sandbox, "lua")?;
    let cap = cfg.max_output_bytes.min(LUA_MAX_TRANSFORM_BYTES);
    let lua_cfg = lua_config_with_fuel(cfg.max_fuel)?;
    #[cfg(not(target_arch = "wasm32"))]
    let has_path = cfg.path.is_some();
    #[cfg(target_arch = "wasm32")]
    let has_path = false;
    if cfg.source.is_some() == has_path {
        return Err(AgentError::InvalidArgument(
            "Lua payload transform requires exactly one of `source` or `path`".to_string(),
        ));
    }
    let stage = if let Some(ref src) = cfg.source {
        if src.len() > MAX_LUA_SCRIPT_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "Lua payload transform source exceeds maximum size of {MAX_LUA_SCRIPT_BYTES} bytes"
            )));
        }
        if src.as_bytes().contains(&0) {
            return Err(AgentError::InvalidArgument(
                "Lua payload transform source contains embedded NUL bytes".to_string(),
            ));
        }
        if src.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "Lua payload transform source must not be empty".to_string(),
            ));
        }
        LuaPayloadTransform::from_source(src, cap, lua_cfg).map_err(map_lua_error)?
    } else {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let p = cfg.path.as_deref().ok_or_else(|| {
                AgentError::InvalidArgument("Lua payload transform missing `path`".to_string())
            })?;
            crate::lua_bridge::load_lua_transform_file(p, cap, lua_cfg, sandbox, false)?
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(AgentError::Unsupported(
                "filesystem Lua transform loading is unsupported on wasm32".to_string(),
            ));
        }
    };
    apply_lua_transform_chain(input, &[stage])
}

pub(crate) fn run_single_stage_in_session(
    inner: &mut SessionInner,
    input: &[u8],
    stage: &AgentTransformStage,
) -> Result<Vec<u8>, AgentError> {
    let sandbox = inner.sandbox_mode;
    let report = apply_agent_transform_chain(
        input,
        std::slice::from_ref(stage),
        sandbox,
        |arch, endian| {
            if let Some(ref isa) = inner.isa
                && isa.info().arch == arch
                && isa.info().endian == endian
            {
                return Ok(Arc::clone(isa));
            }
            crate::session::load_isa_into_cache(inner, arch, endian)
        },
    )?;
    Ok(report.bytes)
}

impl ProjectSession {
    /// Execute a composable [`AgentTransformStage`] chain against `input` under this session's
    /// [`SandboxMode`] and ISA cache.
    pub fn run_payload_transform_chain(
        &self,
        input: &[u8],
        stages: &[AgentTransformStage],
    ) -> Result<TransformChainReport, AgentError> {
        let mut inner = self.lock()?;
        let sandbox = inner.sandbox_mode;
        apply_agent_transform_chain(input, stages, sandbox, |arch, endian| {
            if let Some(ref isa) = inner.isa
                && isa.info().arch == arch
                && isa.info().endian == endian
            {
                return Ok(Arc::clone(isa));
            }
            crate::session::load_isa_into_cache(&mut inner, arch, endian)
        })
    }

    /// Run `stages` over `raw_bytes` and load the decoded payload using `recipe` (or default
    /// [`LoadOptions`] when `recipe` is `None`).
    pub fn load_with_transform_chain(
        &self,
        raw_bytes: &[u8],
        stages: &[AgentTransformStage],
        recipe: Option<&LoadRecipe>,
    ) -> Result<(LoadReport, TransformChainReport), AgentError> {
        self.in_flight.ensure_idle("reload binary")?;
        let chain = self.run_payload_transform_chain(raw_bytes, stages)?;
        let (db, report) = match recipe {
            Some(r) => load_from_recipe(&chain.bytes, r)?,
            None => load_bytes(&chain.bytes, &LoadOptions::default())?,
        };
        let mut inner = self.lock()?;
        self.in_flight.ensure_idle("reload binary")?;
        let saved_isa = inner.isa.clone();
        let new_arch = report.arch;
        let new_endian = report.endian;
        inner.clear_project_caches();
        inner.db = Some(db);
        inner.load_report = Some(report.clone());
        inner.load_options = recipe.map(|r| r.options.clone());
        inner.raw_image_bytes = Some(chain.bytes.clone());
        inner.isa =
            saved_isa.filter(|isa| isa.info().arch == new_arch && isa.info().endian == new_endian);
        Ok((report, chain))
    }
}
