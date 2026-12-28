// SPDX-License-Identifier: MIT OR Apache-2.0
//! Typed `gndli project workspace init|add-target|resolve` helpers (`A4.6`) over
//! [`crate::workspace::SocWorkspace`] (`init_jj`, `register_target`, `resolve_global`, `save_topology`).
//!
//! Requires the `vcs-jj` feature on a native host; otherwise every entry point fails cleanly
//! with [`AgentError::Unsupported`]. Mutating operations (`init`, `add-target`) are rejected
//! under `--secure`.

#![forbid(unsafe_code)]

use std::path::Path;

use gndli_core::{ArchId, Endianness, SocTargetNode, SocTargetRole, TargetId};
use serde::{Deserialize, Serialize};

use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::sandbox::SandboxMode;

/// Diagnostic returned when `project workspace` is invoked without `vcs-jj` support.
pub const SOC_WORKSPACE_UNSUPPORTED: &str =
    "`project workspace` requires the `vcs-jj` feature on a native (non-wasm32) host";

/// Summary of one registered [`SocTargetNode`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocTargetSummaryDto {
    /// Target identifier.
    pub id: String,
    /// Display label.
    pub label: String,
    /// Architectural role.
    pub role: SocTargetRole,
    /// Instruction-set architecture.
    pub arch: ArchId,
    /// Byte ordering.
    pub endian: Endianness,
    /// Hex base load offset.
    pub base_addr: String,
    /// Optional hex entry point.
    pub entry_point: Option<String>,
    /// Optional image path hint.
    pub image_path: Option<String>,
    /// Optional lowercase hex BLAKE3 image digest.
    pub image_digest: Option<String>,
}

impl SocTargetSummaryDto {
    /// Summarize `node`.
    #[must_use]
    pub fn from_node(node: &SocTargetNode) -> Self {
        Self {
            id: node.id.as_str().to_string(),
            label: node.label.clone(),
            role: node.role,
            arch: node.arch,
            endian: node.endian,
            base_addr: format_hex_addr(node.base_addr),
            entry_point: node.entry_point.map(format_hex_addr),
            image_path: node.image_path.clone(),
            image_digest: node.image_digest.map(|d| crate::codec::encode_hex(&d)),
        }
    }
}

/// Result of `project workspace init`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocWorkspaceInitDto {
    /// Canonical project root.
    pub project: String,
    /// SoC topology name.
    pub name: String,
    /// Registered target count.
    pub targets: usize,
}

/// Result of `project workspace add-target`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocWorkspaceAddTargetDto {
    /// Canonical project root.
    pub project: String,
    /// Newly registered target.
    pub target: SocTargetSummaryDto,
    /// Total registered target count after registration.
    pub targets: usize,
    /// Functions discovered when loading the target image.
    pub functions: usize,
    /// `true` once `soc_topology.toml` was persisted.
    pub saved: bool,
}

/// Result of `project workspace resolve`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SocWorkspaceResolveDto {
    /// Canonical project root.
    pub project: String,
    /// Canonical `TARGET:ADDR` global address.
    pub global_addr: String,
    /// Owning target node.
    pub target: SocTargetSummaryDto,
    /// Hex offset inside the target address space.
    pub offset: String,
    /// Hex offset relative to the target base (absent when below the base).
    pub offset_from_base: Option<String>,
    /// `true` when a live [`crate::ProjectSession`] is attached for the target.
    pub session_attached: bool,
}

/// Request for [`soc_workspace_add_target`].
#[derive(Clone, Debug)]
pub struct SocAddTargetRequest<'a> {
    /// Project root holding the `jj-lib` repository.
    pub project: &'a Path,
    /// New target identifier.
    pub id: &'a str,
    /// Target binary image.
    pub binary: &'a Path,
    /// Optional display label (defaults to the identifier).
    pub label: Option<&'a str>,
    /// Architectural role.
    pub role: SocTargetRole,
    /// Optional base load address override.
    pub base_addr: Option<u64>,
    /// Optional entry point override.
    pub entry_point: Option<u64>,
}

/// Parse a CLI [`SocTargetRole`] name (`snake_case` or `kebab-case`).
pub fn parse_soc_target_role(raw: &str) -> Result<SocTargetRole, AgentError> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    let role = match norm.as_str() {
        "boot_rom" => SocTargetRole::BootRom,
        "bootloader" => SocTargetRole::Bootloader,
        "kernel" => SocTargetRole::Kernel,
        "hypervisor" => SocTargetRole::Hypervisor,
        "secure_monitor" => SocTargetRole::SecureMonitor,
        "tee" => SocTargetRole::Tee,
        "modem" => SocTargetRole::Modem,
        "dsp" => SocTargetRole::Dsp,
        "coprocessor" => SocTargetRole::Coprocessor,
        "microcontroller" => SocTargetRole::Microcontroller,
        "shared_library" => SocTargetRole::SharedLibrary,
        "userspace" => SocTargetRole::Userspace,
        "peripheral_firmware" => SocTargetRole::PeripheralFirmware,
        "other" => SocTargetRole::Other,
        other => {
            return Err(AgentError::InvalidArgument(format!(
                "unknown SoC target role `{other}` (expected boot_rom|bootloader|kernel|hypervisor|secure_monitor|tee|modem|dsp|coprocessor|microcontroller|shared_library|userspace|peripheral_firmware|other)"
            )));
        }
    };
    Ok(role)
}

/// Parsed `TARGET:ADDR` global address parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAddrParts<'a> {
    /// Validated owning target identifier.
    pub target: TargetId,
    /// Raw (possibly space-qualified) address inside `target`.
    pub addr: &'a str,
}

/// Split a `TARGET:ADDR` global address into its validated [`TargetId`] and raw address part.
pub fn split_global_target_addr(raw: &str) -> Result<GlobalAddrParts<'_>, AgentError> {
    let Some((target, addr)) = raw.trim().split_once(':') else {
        return Err(AgentError::InvalidArgument(format!(
            "invalid global address `{raw}` (expected TARGET:ADDR)"
        )));
    };
    if addr.trim().is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "invalid global address `{raw}` (missing ADDR after `:`)"
        )));
    }
    Ok(GlobalAddrParts {
        target: TargetId::new(target)?,
        addr,
    })
}

#[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
mod jj_impl {
    use std::path::Path;
    use std::sync::Arc;

    use gndli_core::{GlobalTargetAddr, SocTargetNode, TargetId};
    use gndli_loader::LoadOptions;

    use super::{
        SocAddTargetRequest, SocTargetSummaryDto, SocWorkspaceAddTargetDto, SocWorkspaceInitDto,
        SocWorkspaceResolveDto, split_global_target_addr,
    };
    use crate::codec::{format_hex_addr, parse_qualified_address};
    use crate::error::AgentError;
    use crate::sandbox::SandboxMode;
    use crate::session::{MAX_LOAD_BYTES, ProjectSession, read_regular_file_bounded_checked};
    use crate::vcs::{JjProjectRepo, VcsIdentity};
    use crate::workspace::SocWorkspace;

    pub(super) fn init(
        project: &Path,
        name: &str,
        sandbox: SandboxMode,
    ) -> Result<SocWorkspaceInitDto, AgentError> {
        sandbox.check_host_write("project workspace init")?;
        let mut ws = SocWorkspace::init_jj(project, name, VcsIdentity::default())?;
        ws.set_sandbox_mode(sandbox)?;
        ws.save_topology()?;
        let root = ws.repo().map_or_else(
            || project.display().to_string(),
            |r| r.root().display().to_string(),
        );
        Ok(SocWorkspaceInitDto {
            project: root,
            name: ws.topology().name.clone(),
            targets: ws.topology().targets.len(),
        })
    }

    pub(super) fn add_target(
        req: &SocAddTargetRequest<'_>,
        sandbox: SandboxMode,
    ) -> Result<SocWorkspaceAddTargetDto, AgentError> {
        sandbox.check_host_write("project workspace add-target")?;
        let id = TargetId::new(req.id)?;
        let mut ws = SocWorkspace::open_jj(req.project, VcsIdentity::default())?;
        ws.set_sandbox_mode(sandbox)?;
        if ws.topology().get_target(&id).is_some() {
            return Err(AgentError::InvalidArgument(format!(
                "target `{id}` is already registered in this workspace"
            )));
        }
        let bytes = read_regular_file_bounded_checked(req.binary, MAX_LOAD_BYTES, sandbox)?;
        let session = Arc::new(ProjectSession::new());
        session.set_sandbox_mode(sandbox)?;
        let opts = LoadOptions {
            base_addr: req.base_addr,
            ..LoadOptions::default()
        };
        let (report, _isa_loaded, _lang) = session.load_binary_bytes(&bytes, &opts, false)?;
        let mut node = SocTargetNode::new(
            id,
            req.label.unwrap_or(req.id),
            req.role,
            report.arch,
            report.endian,
        );
        node.base_addr = report.base_addr;
        node.entry_point = req
            .entry_point
            .or_else(|| report.entry_points.first().map(|a| a.offset));
        node.image_digest = Some(*blake3::hash(&bytes).as_bytes());
        node.image_path = Some(req.binary.display().to_string());
        let summary = SocTargetSummaryDto::from_node(&node);
        ws.register_target(node, session)?;
        ws.save_topology()?;
        let root = ws.repo().map_or_else(
            || req.project.display().to_string(),
            |r| r.root().display().to_string(),
        );
        Ok(SocWorkspaceAddTargetDto {
            project: root,
            target: summary,
            targets: ws.topology().targets.len(),
            functions: report.function_count,
            saved: true,
        })
    }

    pub(super) fn resolve(
        project: &Path,
        raw_addr: &str,
        sandbox: SandboxMode,
    ) -> Result<SocWorkspaceResolveDto, AgentError> {
        sandbox.check_regular_dir(project)?;
        // Read-only: open without WAL recovery so `--secure` never triggers host writes.
        let repo = JjProjectRepo::open(project, VcsIdentity::default())?;
        let mut ws = SocWorkspace::new(repo.load_topology()?)?;
        ws.set_sandbox_mode(sandbox)?;
        let parts = split_global_target_addr(raw_addr)?;
        let target = parts.target;
        let space = ws
            .topology()
            .get_target(&target)
            .map(|n| n.default_space)
            .ok_or_else(|| AgentError::NotFound {
                kind: "soc_target",
                id: target.as_str().to_string(),
            })?;
        let addr = parse_qualified_address(parts.addr, space)?;
        let global = GlobalTargetAddr::new(target, addr);
        let (node, session) = ws
            .resolve_global(&global)
            .ok_or_else(|| AgentError::NotFound {
                kind: "soc_target",
                id: global.target.as_str().to_string(),
            })?;
        Ok(SocWorkspaceResolveDto {
            project: repo.root().display().to_string(),
            global_addr: format!("{}:{}", global.target, format_hex_addr(addr.offset)),
            target: SocTargetSummaryDto::from_node(node),
            offset: format_hex_addr(addr.offset),
            offset_from_base: addr.offset.checked_sub(node.base_addr).map(format_hex_addr),
            session_attached: session.is_some(),
        })
    }
}

/// Initialize a new `jj-lib`-backed SoC workspace at `project` (rejected under `--secure`).
pub fn soc_workspace_init(
    project: &Path,
    name: &str,
    sandbox: SandboxMode,
) -> Result<SocWorkspaceInitDto, AgentError> {
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    {
        jj_impl::init(project, name, sandbox)
    }
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    {
        sandbox.check_host_write("project workspace init")?;
        let _unused = (project, name);
        Err(AgentError::Unsupported(
            SOC_WORKSPACE_UNSUPPORTED.to_string(),
        ))
    }
}

/// Load `req.binary`, register it as a new SoC target, and persist `soc_topology.toml`
/// (rejected under `--secure`).
pub fn soc_workspace_add_target(
    req: &SocAddTargetRequest<'_>,
    sandbox: SandboxMode,
) -> Result<SocWorkspaceAddTargetDto, AgentError> {
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    {
        jj_impl::add_target(req, sandbox)
    }
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    {
        sandbox.check_host_write("project workspace add-target")?;
        let _unused = req;
        Err(AgentError::Unsupported(
            SOC_WORKSPACE_UNSUPPORTED.to_string(),
        ))
    }
}

/// Resolve a `TARGET:ADDR` global address against the persisted SoC topology (read-only;
/// permitted under `--secure`).
pub fn soc_workspace_resolve(
    project: &Path,
    raw_addr: &str,
    sandbox: SandboxMode,
) -> Result<SocWorkspaceResolveDto, AgentError> {
    #[cfg(all(feature = "vcs-jj", not(target_arch = "wasm32")))]
    {
        jj_impl::resolve(project, raw_addr, sandbox)
    }
    #[cfg(not(all(feature = "vcs-jj", not(target_arch = "wasm32"))))]
    {
        let _unused = (project, raw_addr, sandbox);
        Err(AgentError::Unsupported(
            SOC_WORKSPACE_UNSUPPORTED.to_string(),
        ))
    }
}
