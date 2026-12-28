//! Bounded backward/forward Code Property Graph (CPG) program slicing on [`ProjectSession`].

#![forbid(unsafe_code)]

use gndli_core::{Address, Function, ProgramView};
use gndli_query::{
    CpgEdgeKind, CpgNodeId, CpgSliceConfig, CpgSliceDirection, DEFAULT_CPG_MAX_EDGES,
    DEFAULT_CPG_MAX_HOPS, DEFAULT_CPG_MAX_NODES, cpg_seeds_at_addr, extract_cpg_slice,
};
use serde::{Deserialize, Serialize};

use crate::codec::{format_hex_addr, parse_qualified_address};
use crate::error::AgentError;
use crate::session::ProjectSession;
use crate::session_mut::resolve_func_in_view;

/// Hard upper bound on caller-requested slice hop distance.
pub const MAX_CPG_SLICE_HOPS: usize = 64;
/// Hard upper bound on caller-requested slice node budget.
pub const MAX_CPG_SLICE_NODES: usize = 65_536;
/// Hard upper bound on caller-requested slice edge budget.
pub const MAX_CPG_SLICE_EDGES: usize = 262_144;

/// Slice traversal direction accepted by CLI / MCP callers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CpgSliceDir {
    /// Follow incoming edges toward definitions, predecessors, and controlling guards.
    #[default]
    Backward,
    /// Follow outgoing edges toward uses, successors, and control-dependent blocks.
    Forward,
    /// Follow both directions.
    Both,
}

impl CpgSliceDir {
    /// Parse `backward|forward|both`.
    pub fn parse(raw: &str) -> Result<Self, AgentError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "backward" | "back" | "bwd" => Ok(Self::Backward),
            "forward" | "fwd" => Ok(Self::Forward),
            "both" => Ok(Self::Both),
            other => Err(AgentError::InvalidArgument(format!(
                "invalid slice direction `{other}` (expected backward|forward|both)"
            ))),
        }
    }

    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Backward => "backward",
            Self::Forward => "forward",
            Self::Both => "both",
        }
    }

    const fn to_query(self) -> CpgSliceDirection {
        match self {
            Self::Backward => CpgSliceDirection::Backward,
            Self::Forward => CpgSliceDirection::Forward,
            Self::Both => CpgSliceDirection::Both,
        }
    }
}

/// Request for [`ProjectSession::extract_cpg_slice`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CpgSliceRequest {
    /// Seed instruction address (`0x...`, `ram:0x...`, or `s<id>:0x...`).
    pub addr: String,
    /// Optional enclosing function selector (auto-detected from `addr` when omitted).
    pub func: Option<String>,
    /// Traversal direction (default `backward`).
    pub direction: CpgSliceDir,
    /// Maximum BFS hop distance (default 3).
    pub max_hops: Option<usize>,
    /// Maximum retained nodes (default 256).
    pub max_nodes: Option<usize>,
    /// Maximum retained edges (default 1024).
    pub max_edges: Option<usize>,
}

/// One node of a [`CpgSliceDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpgSliceNodeDto {
    /// Stable node label (`block:N`, `value:N`, or `effect:N`).
    pub id: String,
    /// Originating guest address (hex).
    pub addr: String,
    /// Owning block index, when known.
    pub block: Option<u64>,
    /// Minimum hop distance from the nearest seed.
    pub hop: usize,
}

/// One directed edge of a [`CpgSliceDto`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpgSliceEdgeDto {
    /// Source node label.
    pub src: String,
    /// Destination node label.
    pub dst: String,
    /// Edge category (`cfg`, `controls`, `data_dep`, `contains`).
    pub kind: String,
}

/// Typed CPG slice response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpgSliceDto {
    /// Sliced function name.
    pub func_name: String,
    /// Sliced function entry (hex).
    pub func_addr: String,
    /// Seed address (hex).
    pub seed_addr: String,
    /// Traversal direction label.
    pub direction: String,
    /// Seed node labels.
    pub seeds: Vec<String>,
    /// Retained nodes.
    pub nodes: Vec<CpgSliceNodeDto>,
    /// Retained edges.
    pub edges: Vec<CpgSliceEdgeDto>,
    /// `true` when node/edge budgets truncated the slice.
    pub truncated: bool,
}

fn node_label(id: CpgNodeId) -> String {
    match id {
        CpgNodeId::Block(b) => format!("block:{}", b.0),
        CpgNodeId::Value(v) => format!("value:{}", v.index()),
        CpgNodeId::Effect(e) => format!("effect:{}", e.index()),
    }
}

const fn edge_label(kind: CpgEdgeKind) -> &'static str {
    match kind {
        CpgEdgeKind::Cfg(_) => "cfg",
        CpgEdgeKind::Controls(_) => "controls",
        CpgEdgeKind::DataDep => "data_dep",
        CpgEdgeKind::Contains => "contains",
    }
}

fn bounded(
    value: Option<usize>,
    default: usize,
    max: usize,
    what: &str,
) -> Result<usize, AgentError> {
    let v = value.unwrap_or(default);
    if v > max {
        return Err(AgentError::InvalidArgument(format!(
            "{what} {v} exceeds limit {max}"
        )));
    }
    Ok(v)
}

fn function_containing(view: &ProgramView, addr: Address) -> Option<Function> {
    // Prefer the nearest preceding entry whose known size covers `addr`, falling back to the
    // nearest preceding entry with an unknown size (raw / stripped images). Seed resolution in
    // the lifted `MidFunc` then confirms that `addr` really belongs to the chosen function.
    view.functions()
        .filter(|f| f.entry.space == addr.space && f.entry.offset <= addr.offset)
        .filter(|f| {
            f.entry.offset == addr.offset
                || f.size
                    .is_none_or(|sz| addr.offset < f.entry.offset.saturating_add(sz))
        })
        .max_by_key(|f| f.entry.offset)
        .cloned()
}

impl ProjectSession {
    /// Extract a bounded backward/forward CPG slice seeded at `req.addr`.
    pub fn extract_cpg_slice(&self, req: &CpgSliceRequest) -> Result<CpgSliceDto, AgentError> {
        let config = CpgSliceConfig {
            max_hops: bounded(
                req.max_hops,
                DEFAULT_CPG_MAX_HOPS,
                MAX_CPG_SLICE_HOPS,
                "max_hops",
            )?,
            max_nodes: bounded(
                req.max_nodes,
                DEFAULT_CPG_MAX_NODES,
                MAX_CPG_SLICE_NODES,
                "max_nodes",
            )?,
            max_edges: bounded(
                req.max_edges,
                DEFAULT_CPG_MAX_EDGES,
                MAX_CPG_SLICE_EDGES,
                "max_edges",
            )?,
            direction: req.direction.to_query(),
            ..CpgSliceConfig::default()
        };
        let mut inner = self.lock()?;
        let view = inner.view()?;
        let default_space = inner.default_space();
        let seed = parse_qualified_address(&req.addr, default_space)?;
        let func = match req.func.as_deref() {
            Some(sel) => resolve_func_in_view(&view, sel, default_space)?,
            None => function_containing(&view, seed).ok_or_else(|| AgentError::NotFound {
                kind: "function containing address",
                id: req.addr.clone(),
            })?,
        };
        let mid = inner.mid_for_func(func.id)?;
        let seeds = cpg_seeds_at_addr(&mid, seed);
        if seeds.is_empty() {
            return Err(AgentError::NotFound {
                kind: "CPG seed node at address",
                id: req.addr.clone(),
            });
        }
        let slice = extract_cpg_slice(&mid, &seeds, &config);
        Ok(CpgSliceDto {
            func_name: func.name.clone(),
            func_addr: format_hex_addr(slice.func_addr.offset),
            seed_addr: format_hex_addr(seed.offset),
            direction: req.direction.as_str().to_string(),
            seeds: slice.seeds.iter().copied().map(node_label).collect(),
            nodes: slice
                .nodes
                .iter()
                .map(|n| CpgSliceNodeDto {
                    id: node_label(n.id),
                    addr: format_hex_addr(n.addr.offset),
                    block: n.block.map(|b| b.0),
                    hop: n.hop,
                })
                .collect(),
            edges: slice
                .edges
                .iter()
                .map(|e| CpgSliceEdgeDto {
                    src: node_label(e.src),
                    dst: node_label(e.dst),
                    kind: edge_label(e.kind).to_string(),
                })
                .collect(),
            truncated: slice.truncated,
        })
    }
}
