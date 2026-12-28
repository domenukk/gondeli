//! Deterministic text and JSON-serializable structured printers for [`MidFunc`] SSA Mid-IR and
//! flat SLEIGH [`PcodeInst`] sequences (including `--no-decompile` workflows).

use core::fmt::Write as _;

use gndli_core::{Address, AddressSpaceId, BlockId, DEFAULT_RAM_SPACE, ProgramView};
use gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst};
use serde::{Deserialize, Serialize};

use crate::ir::{
    CallTarget, EffectOp, ExprId, MidBlock, MidFunc, PureExpr, SlotId, Terminator, ValueId,
};
use crate::ir_meta::{TypeLock, ValueOrigin, format_inferred_type};
pub use crate::ir_ops::format_pcode_opcode;
use crate::ir_ops::{format_pcode_text, format_space_name, format_varnode};

/// Default recursion depth cap when formatting nested [`PureExpr`] trees.
pub const DEFAULT_MAX_EXPR_DEPTH: usize = 32;

const HARD_MAX_EXPR_DEPTH: usize = 128;
const MAX_EXPR_FMT_NODES: usize = 4_096;

/// Formatting controls shared by [`format_mid_func`], [`format_mid_func_view`], and
/// [`format_pcode_ops`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrFormatOptions {
    /// Annotate SSA value definitions, parameters, and slots with inferred/locked types.
    pub include_types: bool,
    /// Append inferred name hints (`HighVar` / `ValueInfo` / register name) to SSA value IDs.
    pub include_names: bool,
    /// Include block address ranges and trailing `; @ 0x...` source addresses on effects.
    pub include_addrs: bool,
    /// Emit value provenance comments (live-ins, effect IDs, hard type locks).
    pub include_origins: bool,
    /// Emit [`EffectOp::Nop`] placeholders (hidden by default).
    pub include_nops: bool,
    /// Emit `mem_phi` nodes and `(mN)` `MemorySSA` version annotations.
    pub include_mem_ssa: bool,
    /// Emit stack-slot declarations in the function header.
    pub include_slots: bool,
    /// Emit recorded [`crate::IrDiagnostic`] entries in the function footer.
    pub include_diagnostics: bool,
    /// Maximum nesting depth when formatting [`PureExpr`] trees (clamped to `1..=128`).
    pub max_expr_depth: usize,
    /// Number of ASCII spaces per indentation level (clamped to `0..=8`).
    pub indent: u8,
}

impl Default for IrFormatOptions {
    fn default() -> Self {
        Self {
            include_types: true,
            include_names: true,
            include_addrs: true,
            include_origins: false,
            include_nops: false,
            include_mem_ssa: true,
            include_slots: true,
            include_diagnostics: true,
            max_expr_depth: DEFAULT_MAX_EXPR_DEPTH,
            indent: 2,
        }
    }
}

impl IrFormatOptions {
    fn effective_depth(&self) -> usize {
        self.max_expr_depth.clamp(1, HARD_MAX_EXPR_DEPTH)
    }

    fn indent_str(&self) -> &'static str {
        &"        "[..usize::from(self.indent.min(8))]
    }
}

/// JSON-serializable structured view of a single SSA [`ValueId`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedValue {
    /// Numeric SSA value identifier (`ValueId.0`).
    pub id: u32,
    /// Canonical display token (e.g. `"v0"` or `"v0[count]"`).
    pub label: String,
    /// Explicit bit-width.
    pub bits: u16,
    /// Formatted inferred or locked type.
    pub ty: String,
    /// `true` when the type is `Hard`-locked against refinement.
    pub type_locked: bool,
    /// Optional resolved name hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Human-readable provenance label.
    pub origin: String,
    /// Coalesced [`crate::HighVarId`] index, if merged.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high_var: Option<u32>,
}

/// JSON-serializable structured view of a stack-frame [`crate::SlotInfo`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedSlot {
    /// Slot identifier (`SlotId.0`).
    pub id: u32,
    /// Signed byte offset relative to function entry stack pointer.
    pub stack_offset: i64,
    /// Slot width in bytes.
    pub size: u32,
    /// `true` if the slot's address escapes.
    pub escaped: bool,
    /// Formatted inferred type.
    pub ty: String,
    /// Optional name hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// JSON-serializable structured view of a coalesced [`crate::HighVar`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedHighVar {
    /// High-variable identifier (`HighVarId.0`).
    pub id: u32,
    /// Optional name hint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Bit-width.
    pub bits: u16,
    /// Formatted merged type.
    pub ty: String,
    /// Sorted member SSA value indices.
    pub members: Vec<u32>,
    /// `true` if any member is a formal parameter.
    pub is_param: bool,
    /// `true` if any member is a function return value.
    pub is_return: bool,
}

/// JSON-serializable structured view of one SSA value phi node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedPhi {
    /// Destination SSA value index (`ValueId.0`).
    pub dst: u32,
    /// Ordered `(pred_block_id, value_id)` pairs.
    pub incoming: Vec<(u64, u32)>,
    /// Single-line formatted text.
    pub text: String,
}

/// JSON-serializable structured view of one `MemorySSA` phi node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedMemPhi {
    /// Destination memory version (`MemVer.0`).
    pub dst_mem: u32,
    /// Ordered `(pred_block_id, mem_version)` pairs.
    pub incoming: Vec<(u64, u32)>,
    /// Single-line formatted text.
    pub text: String,
}

/// JSON-serializable structured view of one [`EffectOp`] inside a block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedEffect {
    /// Arena index (`EffectId.0`).
    pub id: u32,
    /// Short opcode kind (`"assign"`, `"load"`, `"store"`, `"call"`, `"callother"`, etc.).
    pub kind: String,
    /// Optional originating guest address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub addr: Option<String>,
    /// SSA values defined by this effect.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub defs: Vec<u32>,
    /// Memory version consumed by this effect, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub in_mem: Option<u32>,
    /// Memory version produced by this effect, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub out_mem: Option<u32>,
    /// Single-line formatted text (without leading indentation).
    pub text: String,
}

/// JSON-serializable structured view of a block [`Terminator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedTerminator {
    /// Short terminator label (`"return"`, `"jump"`, `"branch"`, `"switch"`, `"indirect"`, `"trap"`).
    pub kind: String,
    /// Sorted, deduplicated successor block IDs.
    pub successors: Vec<u64>,
    /// Single-line formatted text.
    pub text: String,
}

/// JSON-serializable structured view of one [`MidBlock`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedMidBlock {
    /// Block identifier (`BlockId.0`).
    pub id: u64,
    /// Formatted inclusive starting guest address.
    pub start_addr: String,
    /// Formatted exclusive ending guest address.
    pub end_addr: String,
    /// `true` for intra-instruction synthetic split blocks.
    pub is_internal: bool,
    /// SSA value phi nodes at block entry.
    pub phis: Vec<FormattedPhi>,
    /// Optional `MemorySSA` phi node.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mem_phi: Option<FormattedMemPhi>,
    /// Ordered formatted effects.
    pub effects: Vec<FormattedEffect>,
    /// Block terminator.
    pub terminator: FormattedTerminator,
}

/// JSON-serializable structured view of one [`crate::IrDiagnostic`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedDiagnostic {
    /// Short diagnostic category label.
    pub kind: String,
    /// Optional originating guest address.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub addr: Option<String>,
    /// Diagnostic message.
    pub message: String,
}

/// JSON-serializable structured view of a complete [`MidFunc`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedMidFunc {
    /// Function name.
    pub name: String,
    /// Formatted entry guest address.
    pub entry_addr: String,
    /// Architectural default pointer bit-width.
    pub addr_bits: u16,
    /// `"big"` or `"little"`.
    pub endian: String,
    /// Entry block identifier (`BlockId.0`).
    pub entry_block: u64,
    /// Formal parameters in calling-convention order.
    pub params: Vec<FormattedValue>,
    /// Return SSA values.
    pub returns: Vec<FormattedValue>,
    /// Live-in SSA values.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub live_ins: Vec<FormattedValue>,
    /// Stack-frame slots.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub slots: Vec<FormattedSlot>,
    /// Coalesced high-level variables.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub high_vars: Vec<FormattedHighVar>,
    /// Basic blocks ordered by ascending [`gndli_core::BlockId`].
    pub blocks: Vec<FormattedMidBlock>,
    /// Diagnostics.
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub diagnostics: Vec<FormattedDiagnostic>,
}

/// JSON-serializable structured view of a single flat SLEIGH [`PcodeInst`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedPcodeOp {
    /// Zero-based index within the formatted op slice.
    pub index: usize,
    /// Canonical uppercase SLEIGH mnemonic.
    pub opcode: String,
    /// Formatted destination varnode, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// Formatted input varnodes in operand order.
    pub inputs: Vec<String>,
    /// Resolved target address space name for `LOAD`/`STORE`, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_space: Option<String>,
    /// Resolved `CALLOTHER` userop name, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_op: Option<String>,
    /// Single-line formatted text.
    pub text: String,
}

/// Format a [`MidFunc`] into deterministic, human- and LLM-readable SSA Mid-IR text.
#[must_use]
pub fn format_mid_func(
    func: &MidFunc,
    info: Option<&IsaInfo>,
    view: Option<&ProgramView>,
    opts: &IrFormatOptions,
) -> String {
    let s = format_mid_func_view(func, info, view, opts);
    let ind = opts.indent_str();
    let mut out = String::with_capacity(512);
    let params = join_slice(&s.params, |p| {
        if opts.include_types {
            format!("{}: {}", p.label, p.ty)
        } else {
            p.label.clone()
        }
    });
    let _w = write!(out, "fn {}({params})", s.name);
    if !s.returns.is_empty() && opts.include_types {
        if s.returns.len() == 1 {
            let _w = write!(out, " -> {}", s.returns[0].ty);
        } else {
            let _w = write!(out, " -> ({})", join_slice(&s.returns, |r| r.ty.clone()));
        }
    }
    if opts.include_addrs {
        let _w = write!(out, " @ {}", s.entry_addr);
    }
    let _w = writeln!(
        out,
        "  // {}-bit {} entry={} blocks={} values={} mem_in={}",
        s.addr_bits,
        s.endian,
        func.entry,
        s.blocks.len(),
        func.values.len(),
        func.entry_mem,
    );
    if opts.include_origins {
        for lv in &s.live_ins {
            let ty = if opts.include_types {
                format!(": {}", lv.ty)
            } else {
                String::new()
            };
            let _w = writeln!(out, "{ind}; live_in {}{ty} = {}", lv.label, lv.origin);
        }
    }
    if opts.include_slots {
        for slot in &s.slots {
            let name = slot
                .name
                .as_deref()
                .filter(|_| opts.include_names)
                .map_or(String::new(), |n| format!("[{n}]"));
            let ty = if opts.include_types {
                format!(": {}", slot.ty)
            } else {
                String::new()
            };
            let esc = if slot.escaped { " escaped" } else { "" };
            let sign = if slot.stack_offset < 0 { '-' } else { '+' };
            let _w = writeln!(
                out,
                "{ind}; slot s{}{name}{ty} @ sp{sign}0x{:x} (size={}){esc}",
                slot.id,
                slot.stack_offset.unsigned_abs(),
                slot.size
            );
        }
    }
    for block in &s.blocks {
        let range = if opts.include_addrs {
            format!("  // [{}..{})", block.start_addr, block.end_addr)
        } else {
            String::new()
        };
        let int = if block.is_internal {
            if opts.include_addrs {
                " internal"
            } else {
                "  // internal"
            }
        } else {
            ""
        };
        let _w = writeln!(out, "\n{}:{range}{int}", BlockId(block.id));
        for phi in &block.phis {
            let _w = writeln!(out, "{ind}{}", phi.text);
        }
        if let Some(ref mphi) = block.mem_phi {
            let _w = writeln!(out, "{ind}{}", mphi.text);
        }
        for eff in &block.effects {
            let _w = write!(out, "{ind}{}", eff.text);
            if opts.include_addrs
                && let Some(ref addr) = eff.addr
            {
                let _w = write!(out, "  ; @ {addr}");
            }
            out.push('\n');
        }
        let _w = writeln!(out, "{ind}{}", block.terminator.text);
    }
    if opts.include_diagnostics && !s.diagnostics.is_empty() {
        out.push('\n');
        for d in &s.diagnostics {
            let at = d
                .addr
                .as_deref()
                .filter(|_| opts.include_addrs)
                .map_or(String::new(), |a| format!(" @ {a}"));
            let _w = writeln!(out, "; diag[{}]{at}: {}", d.kind, d.message);
        }
    }
    out
}

/// Build a JSON-serializable structured view ([`FormattedMidFunc`]) of `func`.
#[must_use]
pub fn format_mid_func_view(
    func: &MidFunc,
    info: Option<&IsaInfo>,
    view: Option<&ProgramView>,
    opts: &IrFormatOptions,
) -> FormattedMidFunc {
    FmtCtx {
        func,
        info,
        view,
        opts,
    }
    .build_func_view()
}

/// Format a slice of flat SLEIGH [`PcodeInst`] operations into deterministic text.
#[must_use]
pub fn format_pcode_ops(
    ops: &[PcodeInst],
    info: Option<&IsaInfo>,
    opts: &IrFormatOptions,
) -> String {
    let ind = opts.indent_str();
    let mut out = String::with_capacity(ops.len().saturating_mul(48));
    for item in format_pcode_ops_view(ops, info) {
        if opts.include_addrs {
            let _w = writeln!(out, "{ind}[{:02}] {}", item.index, item.text);
        } else {
            let _w = writeln!(out, "{ind}{}", item.text);
        }
    }
    out
}

/// Build a JSON-serializable structured view of a slice of flat SLEIGH [`PcodeInst`] operations.
#[must_use]
pub fn format_pcode_ops_view(ops: &[PcodeInst], info: Option<&IsaInfo>) -> Vec<FormattedPcodeOp> {
    ops.iter()
        .enumerate()
        .map(|(index, inst)| {
            let opcode = format_pcode_opcode(inst.op).to_string();
            let output = inst.output.map(|vn| format_varnode(vn, info));
            let inputs: Vec<String> = inst
                .inputs
                .iter()
                .map(|&v| format_varnode(v, info))
                .collect();
            let target_space = inst.target_space.map(|sp| format_space_name(sp, info));
            let user_op = inst.user_op.map(|u| {
                info.and_then(|i| i.user_op_name(u))
                    .map_or_else(|| format!("userop#{}", u.0), str::to_string)
            });
            let text = format_pcode_text(inst, info, &opcode, output.as_deref(), &inputs);
            FormattedPcodeOp {
                index,
                opcode,
                output,
                inputs,
                target_space,
                user_op,
                text,
            }
        })
        .collect()
}

/// Format a single decoded machine instruction followed by its lowered flat P-Code ops.
#[must_use]
pub fn format_decoded_inst(
    inst: &DecodedInst,
    info: Option<&IsaInfo>,
    opts: &IrFormatOptions,
) -> String {
    let mut out = String::with_capacity(64 + inst.ops.len().saturating_mul(40));
    if opts.include_addrs {
        let _w = write!(out, "{}: ", format_address(inst.addr, info));
    }
    out.push_str(&inst.display_text());
    out.push('\n');
    out.push_str(&format_pcode_ops(&inst.ops, info, opts));
    out
}

struct FmtCtx<'a> {
    func: &'a MidFunc,
    info: Option<&'a IsaInfo>,
    view: Option<&'a ProgramView>,
    opts: &'a IrFormatOptions,
}

impl FmtCtx<'_> {
    fn build_func_view(&self) -> FormattedMidFunc {
        let live_ins = self
            .func
            .values
            .iter()
            .enumerate()
            .filter(|(_, vi)| matches!(vi.origin, ValueOrigin::LiveIn(_)))
            .map(|(i, _)| self.value_struct(ValueId(i as u32)))
            .collect();
        let slots = if self.opts.include_slots {
            self.func
                .slots
                .iter()
                .map(|s| FormattedSlot {
                    id: s.id.0,
                    stack_offset: s.stack_offset,
                    size: s.size,
                    escaped: s.escaped,
                    ty: format_inferred_type(&s.ty, self.view, 0),
                    name: s.name_hint.clone().or_else(|| {
                        s.high_var
                            .and_then(|h| self.func.high_vars.get(h.index()))
                            .and_then(|h| h.name_hint.clone())
                    }),
                })
                .collect()
        } else {
            Vec::new()
        };
        let high_vars = self
            .func
            .high_vars
            .iter()
            .map(|h| FormattedHighVar {
                id: h.id.0,
                name: h.name_hint.clone(),
                bits: h.bits,
                ty: format_inferred_type(&h.ty, self.view, 0),
                members: h.members.iter().map(|v| v.0).collect(),
                is_param: h.is_param,
                is_return: h.is_return,
            })
            .collect();
        let diagnostics = if self.opts.include_diagnostics {
            self.func
                .diagnostics
                .iter()
                .map(|d| FormattedDiagnostic {
                    kind: d.kind.as_str().to_string(),
                    addr: d.addr.map(|a| format_address(a, self.info)),
                    message: d.message.clone(),
                })
                .collect()
        } else {
            Vec::new()
        };
        FormattedMidFunc {
            name: self.func.name.clone(),
            entry_addr: format_address(self.func.entry_addr, self.info),
            addr_bits: self.func.addr_bits,
            endian: if self.func.big_endian {
                "big"
            } else {
                "little"
            }
            .to_string(),
            entry_block: self.func.entry.0,
            params: self
                .func
                .params
                .iter()
                .map(|&v| self.value_struct(v))
                .collect(),
            returns: self
                .func
                .returns
                .iter()
                .map(|&v| self.value_struct(v))
                .collect(),
            live_ins,
            slots,
            high_vars,
            blocks: self
                .func
                .blocks
                .values()
                .map(|b| self.block_struct(b))
                .collect(),
            diagnostics,
        }
    }

    fn value_name(&self, vid: ValueId) -> Option<String> {
        let vi = self.func.values.get(vid.index())?;
        if let Some(ref h) = vi.name_hint
            && !h.is_empty()
        {
            return Some(h.clone());
        }
        if let Some(hv) = vi.high_var.and_then(|h| self.func.high_vars.get(h.index()))
            && let Some(ref h) = hv.name_hint
            && !h.is_empty()
        {
            return Some(h.clone());
        }
        vi.source
            .and_then(|src| self.info.and_then(|i| i.registers.exact(src)))
            .map(|r| r.name.clone())
    }

    fn val_label(&self, vid: ValueId) -> String {
        if self.opts.include_names
            && let Some(name) = self.value_name(vid)
        {
            format!("{vid}[{name}]")
        } else {
            vid.to_string()
        }
    }

    fn val_def(&self, vid: ValueId) -> String {
        let label = self.val_label(vid);
        let Some(vi) = self
            .opts
            .include_types
            .then(|| self.func.values.get(vid.index()))
            .flatten()
        else {
            return label;
        };
        let ty = format_inferred_type(&vi.ty, self.view, 0);
        if self.opts.include_origins && vi.type_lock == TypeLock::Hard {
            format!("{label}: {ty} /* locked */")
        } else {
            format!("{label}: {ty}")
        }
    }

    fn value_struct(&self, vid: ValueId) -> FormattedValue {
        let (name, label) = (self.value_name(vid), self.val_label(vid));
        match self.func.values.get(vid.index()) {
            Some(vi) => FormattedValue {
                id: vid.0,
                label,
                bits: vi.bits,
                ty: format_inferred_type(&vi.ty, self.view, 0),
                type_locked: vi.type_lock == TypeLock::Hard,
                name,
                origin: match vi.origin {
                    ValueOrigin::Param(i) => format!("param({i})"),
                    ValueOrigin::LiveIn(vn) => format!("livein({})", format_varnode(vn, self.info)),
                    ValueOrigin::Effect(e) => format!("effect({e})"),
                    ValueOrigin::Phi(b) => format!("phi({b})"),
                    ValueOrigin::CallRet { call, index } => format!("callret({call}, {index})"),
                    ValueOrigin::Synthetic => "synthetic".to_string(),
                },
                high_var: vi.high_var.map(|h| h.0),
            },
            None => FormattedValue {
                id: vid.0,
                label,
                bits: 0,
                ty: "<invalid>".to_string(),
                type_locked: false,
                name: None,
                origin: "unknown".to_string(),
                high_var: None,
            },
        }
    }

    fn block_struct(&self, block: &MidBlock) -> FormattedMidBlock {
        let phis = block
            .phis
            .iter()
            .map(|p| {
                let inc = join_slice(&p.incoming, |&(b, v)| format!("{b}: {}", self.val_label(v)));
                FormattedPhi {
                    dst: p.dst.0,
                    incoming: p.incoming.iter().map(|&(b, v)| (b.0, v.0)).collect(),
                    text: format!("{} = phi({inc})", self.val_def(p.dst)),
                }
            })
            .collect();
        let mem_phi = self.opts.include_mem_ssa.then(|| {
            block.mem_phi.as_ref().map(|(dst, inc)| {
                let body = join_slice(inc, |&(b, m)| format!("{b}: {m}"));
                FormattedMemPhi {
                    dst_mem: dst.0,
                    incoming: inc.iter().map(|&(b, m)| (b.0, m.0)).collect(),
                    text: format!("{dst} = mem_phi({body})"),
                }
            })
        });
        let mut effects = Vec::with_capacity(block.effects.len());
        for &eid in &block.effects {
            let Some(eff) = self.func.effects.get(eid.index()) else {
                effects.push(FormattedEffect {
                    id: eid.0,
                    kind: "invalid".to_string(),
                    addr: None,
                    defs: Vec::new(),
                    in_mem: None,
                    out_mem: None,
                    text: format!("<invalid {eid}>"),
                });
                continue;
            };
            if matches!(eff, EffectOp::Nop) && !self.opts.include_nops {
                continue;
            }
            let (kind, mut text) = self.fmt_effect(eff);
            if self.opts.include_origins {
                let _w = write!(text, "  /* {eid} */");
            }
            let mut defs = Vec::new();
            eff.for_each_def(|d| defs.push(d.0));
            let addr = self
                .opts
                .include_addrs
                .then(|| self.func.origin_addrs.get(eid.index()).copied().flatten())
                .flatten()
                .map(|a| format_address(a, self.info));
            effects.push(FormattedEffect {
                id: eid.0,
                kind: kind.to_string(),
                addr,
                defs,
                in_mem: self
                    .opts
                    .include_mem_ssa
                    .then(|| eff.use_mem())
                    .flatten()
                    .map(|m| m.0),
                out_mem: self
                    .opts
                    .include_mem_ssa
                    .then(|| eff.def_mem())
                    .flatten()
                    .map(|m| m.0),
                text,
            });
        }
        let (kind, text) = self.fmt_terminator(&block.term);
        FormattedMidBlock {
            id: block.id.0,
            start_addr: format_address(block.origin_range.start_addr(), self.info),
            end_addr: format_address(block.origin_range.end_addr(), self.info),
            is_internal: block.is_internal,
            phis,
            mem_phi: mem_phi.flatten(),
            effects,
            terminator: FormattedTerminator {
                kind: kind.to_string(),
                successors: block.term.successors().into_iter().map(|b| b.0).collect(),
                text,
            },
        }
    }

    fn space_name(&self, sp: AddressSpaceId) -> String {
        if self.info.is_some() {
            return format_space_name(sp, self.info);
        }
        if sp == self.func.default_space {
            "ram".to_string()
        } else if sp == self.func.register_space {
            "register".to_string()
        } else if sp == self.func.unique_space {
            "unique".to_string()
        } else if sp == self.func.const_space {
            "const".to_string()
        } else {
            format!("s{}", sp.0)
        }
    }

    fn slot_label(&self, slot: SlotId) -> String {
        if self.opts.include_names
            && let Some(ref n) = self
                .func
                .slots
                .get(slot.index())
                .and_then(|s| s.name_hint.clone())
            && !n.is_empty()
        {
            return format!("{slot}[{n}]");
        }
        slot.to_string()
    }

    fn mem_suffix(&self, m: crate::ir::MemVer) -> String {
        if self.opts.include_mem_ssa {
            format!(" ({m})")
        } else {
            String::new()
        }
    }

    fn fmt_expr_root(&self, id: ExprId) -> String {
        let mut remaining = MAX_EXPR_FMT_NODES;
        self.expr_str(id, 0, &mut remaining)
    }

    fn expr_str(&self, id: ExprId, depth: usize, rem: &mut usize) -> String {
        if depth >= self.opts.effective_depth() || *rem == 0 {
            return id.to_string();
        }
        *rem -= 1;
        let Some(expr) = self.func.exprs.get(id.index()) else {
            return format!("<invalid {id}>");
        };
        let d = depth + 1;
        match expr {
            PureExpr::Const { bits, value } => format!("{value:#x}:i{bits}"),
            PureExpr::Value(v) => self.val_label(*v),
            PureExpr::Unary { op, arg, .. } => {
                format!("{}({})", op.as_str(), self.expr_str(*arg, d, rem))
            }
            PureExpr::Binary { op, lhs, rhs, .. } => {
                let l = self.expr_str(*lhs, d, rem);
                let r = self.expr_str(*rhs, d, rem);
                format!("({l} {} {r})", op.as_str())
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                ..
            } => {
                let c = self.expr_str(*cond, d, rem);
                let t = self.expr_str(*then_val, d, rem);
                let e = self.expr_str(*else_val, d, rem);
                format!("({c} ? {t} : {e})")
            }
            PureExpr::Extract { low_bit, bits, src } => {
                format!(
                    "extract({}, {low_bit}, {bits})",
                    self.expr_str(*src, d, rem)
                )
            }
            PureExpr::Insert {
                low_bit, dst, src, ..
            } => {
                let dv = self.expr_str(*dst, d, rem);
                let sv = self.expr_str(*src, d, rem);
                format!("insert({dv}, {sv}, {low_bit})")
            }
            PureExpr::Concat { hi, lo, .. } => {
                let hv = self.expr_str(*hi, d, rem);
                let lv = self.expr_str(*lo, d, rem);
                format!("concat({hv}, {lv})")
            }
            PureExpr::Cast { bits, kind, src } => {
                format!("{}.i{bits}({})", kind.as_str(), self.expr_str(*src, d, rem))
            }
            PureExpr::AddrOf { slot, .. } => format!("&{}", self.slot_label(*slot)),
            PureExpr::GlobalAddr { addr, .. } => self
                .view
                .and_then(|v| v.symbols_at(*addr).first().map(|s| s.name.clone()))
                .map_or_else(
                    || format!("@{}", format_address(*addr, self.info)),
                    |name| format!("@{name}"),
                ),
            PureExpr::PtrAdd {
                base,
                index,
                stride,
                ..
            } => {
                let bv = self.expr_str(*base, d, rem);
                let iv = self.expr_str(*index, d, rem);
                format!("ptr_add({bv}, {iv}, {stride})")
            }
            PureExpr::PtrSub { base, offset, .. } => {
                format!("ptr_sub({}, {offset})", self.expr_str(*base, d, rem))
            }
            PureExpr::FieldAccess {
                base,
                field_name,
                field_offset,
                ..
            } => {
                format!(
                    "&{}->{field_name}(+{field_offset:#x})",
                    self.expr_str(*base, d, rem)
                )
            }
            PureExpr::Unknown { bits, reason } => format!("unknown.i{bits}({reason:?})"),
        }
    }

    fn fmt_effect(&self, eff: &EffectOp) -> (&'static str, String) {
        match eff {
            EffectOp::Assign { dst, expr } => (
                "assign",
                format!("{} = {}", self.val_def(*dst), self.fmt_expr_root(*expr)),
            ),
            EffectOp::Load {
                dst,
                space,
                addr,
                size,
                mem,
                volatile,
            } => {
                let vol = if *volatile { " volatile" } else { "" };
                let s = format!(
                    "{} = load{vol} {}[{}]:{size}{}",
                    self.val_def(*dst),
                    self.space_name(*space),
                    self.fmt_expr_root(*addr),
                    self.mem_suffix(*mem)
                );
                ("load", s)
            }
            EffectOp::Store {
                out_mem,
                in_mem,
                space,
                addr,
                val,
                size,
                volatile,
            } => {
                let vol = if *volatile { " volatile" } else { "" };
                let lhs = if self.opts.include_mem_ssa {
                    format!("{out_mem} = ")
                } else {
                    String::new()
                };
                let s = format!(
                    "{lhs}store{vol} {}[{}]:{size} <- {}{}",
                    self.space_name(*space),
                    self.fmt_expr_root(*addr),
                    self.fmt_expr_root(*val),
                    self.mem_suffix(*in_mem)
                );
                ("store", s)
            }
            EffectOp::Call {
                target,
                args,
                rets,
                in_mem,
                out_mem,
            } => {
                let mut lhs: Vec<String> = rets.iter().map(|&r| self.val_def(r)).collect();
                if self.opts.include_mem_ssa {
                    lhs.push(out_mem.to_string());
                }
                let prefix = if lhs.is_empty() {
                    String::new()
                } else {
                    format!("{} = ", lhs.join(", "))
                };
                let tgt = match target {
                    CallTarget::Direct(a) => self
                        .view
                        .and_then(|v| {
                            v.function_at(*a)
                                .map(|f| f.name.clone())
                                .or_else(|| v.symbols_at(*a).first().map(|s| s.name.clone()))
                        })
                        .unwrap_or_else(|| format_address(*a, self.info)),
                    CallTarget::Indirect(e) => format!("[{}]", self.fmt_expr_root(*e)),
                };
                let a = join_slice(args, |&e| self.fmt_expr_root(e));
                (
                    "call",
                    format!("{prefix}call {tgt}({a}){}", self.mem_suffix(*in_mem)),
                )
            }
            EffectOp::CallOther {
                user_op,
                args,
                dst,
                in_mem,
                out_mem,
            } => {
                let mut lhs = Vec::new();
                if let Some(d) = dst {
                    lhs.push(self.val_def(*d));
                }
                if self.opts.include_mem_ssa {
                    lhs.push(out_mem.to_string());
                }
                let prefix = if lhs.is_empty() {
                    String::new()
                } else {
                    format!("{} = ", lhs.join(", "))
                };
                let name = self
                    .info
                    .and_then(|i| i.user_op_name(*user_op))
                    .map_or_else(|| format!("userop#{}", user_op.0), str::to_string);
                let a = join_slice(args, |&e| self.fmt_expr_root(e));
                (
                    "callother",
                    format!("{prefix}callother {name}({a}){}", self.mem_suffix(*in_mem)),
                )
            }
            EffectOp::StoreSlot {
                slot,
                offset,
                size,
                val,
            } => (
                "store_slot",
                format!(
                    "store_slot {}+{offset:#x}:{size} <- {}",
                    self.slot_label(*slot),
                    self.fmt_expr_root(*val)
                ),
            ),
            EffectOp::LoadSlot {
                dst,
                slot,
                offset,
                size,
            } => (
                "load_slot",
                format!(
                    "{} = load_slot {}+{offset:#x}:{size}",
                    self.val_def(*dst),
                    self.slot_label(*slot)
                ),
            ),
            EffectOp::Nop => ("nop", "nop".to_string()),
        }
    }

    fn fmt_terminator(&self, term: &Terminator) -> (&'static str, String) {
        match term {
            Terminator::Return(vals) if vals.is_empty() => ("return", "return".to_string()),
            Terminator::Return(vals) => (
                "return",
                format!("return {}", join_slice(vals, |&v| self.fmt_expr_root(v))),
            ),
            Terminator::Jump(bb) => ("jump", format!("jump {bb}")),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => (
                "branch",
                format!(
                    "branch {} ? {then_bb} : {else_bb}",
                    self.fmt_expr_root(*cond)
                ),
            ),
            Terminator::Switch {
                val,
                cases,
                default,
            } => {
                let mut arms: Vec<String> = cases
                    .iter()
                    .map(|(k, b)| format!("{k:#x} => {b}"))
                    .collect();
                arms.push(format!("_ => {default}"));
                (
                    "switch",
                    format!("switch {} [{}]", self.fmt_expr_root(*val), arms.join(", ")),
                )
            }
            Terminator::Indirect(e) => {
                ("indirect", format!("indirect [{}]", self.fmt_expr_root(*e)))
            }
            Terminator::Trap(r) => ("trap", format!("trap({r:?})")),
        }
    }
}

fn join_slice<T>(items: &[T], mut f: impl FnMut(&T) -> String) -> String {
    items.iter().map(&mut f).collect::<Vec<_>>().join(", ")
}

fn format_address(addr: Address, info: Option<&IsaInfo>) -> String {
    if addr.space == DEFAULT_RAM_SPACE || info.is_some_and(|i| i.default_space == addr.space) {
        format!("0x{:x}", addr.offset)
    } else if let Some(sp) = info.and_then(|i| i.space(addr.space)) {
        format!("{}:0x{:x}", sp.name, addr.offset)
    } else {
        format!("s{}:0x{:x}", addr.space.0, addr.offset)
    }
}
