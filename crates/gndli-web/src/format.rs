//! Pure deterministic parsing and formatting helpers for `gndli-web`.

#![forbid(unsafe_code)]

use core::fmt::Write as _;

use gndli_core::{
    Address, AddressSpaceId, ArchId, DEFAULT_RAM_SPACE, Endianness, ProgramView, SymbolKind,
};
use gndli_ir::{CallTarget, EffectOp, ExprId, MidFunc, PureExpr, Terminator};
use gndli_query::Atom;
use gndli_sleigh::CompiledIsa;
use serde::Serialize;

use crate::error::WebError;
use crate::rpc_types::QueryAtomDto;

/// Maximum recursion depth when printing nested [`PureExpr`] trees.
const MAX_EXPR_FMT_DEPTH: usize = 32;

/// Formatted human-readable Mid-IR text paired with per-block summary descriptors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormattedMidFunc {
    /// Deterministic text rendering of the function's SSA blocks.
    pub text: String,
    /// Per-block summary metadata in sorted block order.
    pub blocks: Vec<MidBlockSummary>,
}

/// Summary descriptor for a single basic block returned by `mid_ir`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MidBlockSummary {
    /// Block numeric identifier (`BlockId.0`).
    pub id: u64,
    /// Formatted starting guest address.
    pub start_addr: String,
    /// Formatted exclusive ending guest address.
    pub end_addr: String,
    /// Number of SSA phi nodes at block entry.
    pub phi_count: usize,
    /// Number of non-`Nop` stateful effects in this block.
    pub effect_count: usize,
    /// Short terminator label (`return`, `jump`, `branch`, `switch`, `indirect`, `trap`).
    pub terminator: &'static str,
    /// Successor block IDs in deterministic sorted order.
    pub successors: Vec<u64>,
}

/// Format an address offset as lowercase `0x`-prefixed hexadecimal.
#[must_use]
pub fn format_hex_u64(value: u64) -> String {
    format!("0x{value:x}")
}

/// Format a qualified [`Address`] using `0x...` for default RAM and `sN:0x...` otherwise.
#[must_use]
pub fn format_address(addr: Address) -> String {
    if addr.space == DEFAULT_RAM_SPACE {
        format_hex_u64(addr.offset)
    } else {
        addr.to_string()
    }
}

/// Encode raw bytes as lowercase hexadecimal.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode a hexadecimal string (ignoring ASCII whitespace and an optional leading `0x`)
/// up to `max_bytes` decoded output bytes.
pub fn decode_hex(input: &str, max_bytes: usize) -> Result<Vec<u8>, WebError> {
    let trimmed = input.trim();
    let body = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);

    let mut out = Vec::with_capacity((body.len() / 2).min(max_bytes.min(64 * 1024)));
    let mut hi: Option<u8> = None;
    for byte in body.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        let nibble = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + 10,
            b'A'..=b'F' => byte - b'A' + 10,
            other => {
                return Err(WebError::invalid_param(
                    "bytes_hex",
                    format!("invalid hex byte 0x{other:02x}"),
                ));
            }
        };
        if let Some(high) = hi.take() {
            if out.len() >= max_bytes {
                return Err(WebError::InputTooLarge {
                    len: out.len().saturating_add(1),
                    max: max_bytes,
                });
            }
            out.push((high << 4) | nibble);
        } else {
            hi = Some(nibble);
        }
    }
    if hi.is_some() {
        return Err(WebError::invalid_param(
            "bytes_hex",
            "odd number of hexadecimal digits",
        ));
    }
    Ok(out)
}

/// Parse a qualified [`Address`] from decimal, `0x...`, or `sN:0x...` notation.
///
/// When no `sN:` prefix is present, `default_space` is used.
pub fn parse_qualified_address_str(
    raw: &str,
    default_space: AddressSpaceId,
) -> Result<Address, WebError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(WebError::invalid_param("addr", "address string is empty"));
    }
    let (space, body) = if let Some(rest) = trimmed.strip_prefix('s') {
        match rest.split_once(':') {
            Some((space_digits, after))
                if !space_digits.is_empty() && space_digits.bytes().all(|b| b.is_ascii_digit()) =>
            {
                let id = space_digits.parse::<u16>().map_err(|err| {
                    WebError::invalid_param("addr", format!("invalid address space id: {err}"))
                })?;
                (AddressSpaceId(id), after.trim())
            }
            _ => (default_space, trimmed),
        }
    } else {
        (default_space, trimmed)
    };
    let offset = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        if hex.is_empty() {
            return Err(WebError::invalid_param("addr", "missing hex digits"));
        }
        u64::from_str_radix(hex, 16)
            .map_err(|err| WebError::invalid_param("addr", format!("invalid hex address: {err}")))?
    } else {
        body.parse::<u64>()
            .map_err(|err| WebError::invalid_param("addr", format!("invalid address: {err}")))?
    };
    Ok(Address::new(space, offset))
}

/// Parse an unsigned 64-bit address offset from decimal, `0x...`, or `s0:0x...` notation.
///
/// Rejects non-default `sN:` space prefixes instead of silently discarding them.
pub fn parse_address_str(raw: &str) -> Result<u64, WebError> {
    let addr = parse_qualified_address_str(raw, DEFAULT_RAM_SPACE)?;
    if addr.space != DEFAULT_RAM_SPACE {
        return Err(WebError::invalid_param(
            "addr",
            format!(
                "non-default address space `{}` requires a qualified address",
                addr.space
            ),
        ));
    }
    Ok(addr.offset)
}

/// Parse an [`ArchId`] from a case-insensitive architecture name.
pub fn parse_arch(raw: &str) -> Result<ArchId, WebError> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "x86" | "i386" | "i686" | "ia32" => Ok(ArchId::X86),
        "x86_64" | "x86-64" | "amd64" | "x64" => Ok(ArchId::X86_64),
        "arm" | "arm32" | "armv7" | "aarch32" => Ok(ArchId::Arm),
        "thumb" | "thumb2" | "t32" => Ok(ArchId::Thumb),
        "aarch64" | "arm64" => Ok(ArchId::Aarch64),
        "riscv32" | "rv32" => Ok(ArchId::Riscv32),
        "riscv64" | "rv64" => Ok(ArchId::Riscv64),
        "mips32" | "mips" => Ok(ArchId::Mips32),
        "mips64" => Ok(ArchId::Mips64),
        _ => {
            if let Some(inner) = norm
                .strip_prefix("custom(")
                .and_then(|s| s.strip_suffix(')'))
            {
                let id = inner.trim().parse::<u32>().map_err(|err| {
                    WebError::invalid_param("arch", format!("invalid custom arch id: {err}"))
                })?;
                return Ok(ArchId::Custom(id));
            }
            Err(WebError::invalid_param(
                "arch",
                format!("unsupported architecture `{raw}`"),
            ))
        }
    }
}

/// Parse an [`Endianness`] from a case-insensitive name.
pub fn parse_endian(raw: &str) -> Result<Endianness, WebError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "le" | "little" | "little-endian" | "little_endian" => Ok(Endianness::Little),
        "be" | "big" | "big-endian" | "big_endian" => Ok(Endianness::Big),
        _ => Err(WebError::invalid_param(
            "endian",
            format!("expected `little` or `big`, got `{raw}`"),
        )),
    }
}

/// Parse a [`SymbolKind`] from a case-insensitive string.
pub fn parse_symbol_kind(raw: &str) -> Result<SymbolKind, WebError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "function" | "func" | "fn" => Ok(SymbolKind::Function),
        "data" | "object" => Ok(SymbolKind::Data),
        "import" | "imp" => Ok(SymbolKind::Import),
        "export" | "exp" => Ok(SymbolKind::Export),
        "label" | "code" => Ok(SymbolKind::Label),
        "mapping" => Ok(SymbolKind::Mapping),
        "section" => Ok(SymbolKind::Section),
        "unknown" => Ok(SymbolKind::Unknown),
        _ => Err(WebError::invalid_param(
            "kind",
            format!("unsupported symbol kind `{raw}`"),
        )),
    }
}

/// Convert a `GNDQL` [`Atom`] into a compact, deterministic typed JSON representation.
#[must_use]
pub fn atom_to_json(atom: &Atom) -> QueryAtomDto {
    match atom {
        Atom::Int(v) => match i64::try_from(*v) {
            Ok(n) => QueryAtomDto::Int(n),
            Err(_overflow) => QueryAtomDto::Str(v.to_string()),
        },
        Atom::Uint(v) => match u64::try_from(*v) {
            Ok(n) => QueryAtomDto::Uint(n),
            Err(_overflow) => QueryAtomDto::Str(v.to_string()),
        },
        Atom::Str(s) => QueryAtomDto::Str(s.clone()),
        Atom::Addr(a) => QueryAtomDto::Str(format_address(*a)),
        Atom::Bool(b) => QueryAtomDto::Bool(*b),
    }
}

/// Format a [`MidFunc`] into a deterministic human-readable SSA summary plus per-block metadata.
#[must_use]
pub fn format_mid_func(mid: &MidFunc, isa: &CompiledIsa, view: &ProgramView) -> FormattedMidFunc {
    let mut out = String::with_capacity(512);
    let _w = write!(out, "fn {}(", mid.name);
    for (idx, param) in mid.params.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        let bits = mid.values.get(param.index()).map_or(0, |v| v.bits);
        let _w = write!(out, "{param}:i{bits}");
    }
    let _w = writeln!(
        out,
        ") @ {}  // entry={} blocks={} values={} slots={}",
        format_address(mid.entry_addr),
        mid.entry,
        mid.blocks.len(),
        mid.values.len(),
        mid.slots.len()
    );

    if !mid.slots.is_empty() {
        let _w = writeln!(out, "  ; stack slots: {}", mid.slots.len());
    }

    let mut summaries = Vec::with_capacity(mid.blocks.len());
    let info = isa.info();
    for block in mid.blocks.values() {
        let _w = writeln!(
            out,
            "\n{}:  // [{}..{}){}",
            block.id,
            format_hex_u64(block.origin_range.start),
            format_hex_u64(block.origin_range.end),
            if block.is_internal { " internal" } else { "" }
        );

        for phi in &block.phis {
            let _w = write!(out, "  {} = phi(", phi.dst);
            for (idx, (pred, val)) in phi.incoming.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                let _w = write!(out, "{pred}: {val}");
            }
            out.push_str(")\n");
        }

        if let Some((dst_mem, incoming)) = &block.mem_phi {
            let _w = write!(out, "  {dst_mem} = mem_phi(");
            for (idx, (pred, mem)) in incoming.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                let _w = write!(out, "{pred}: {mem}");
            }
            out.push_str(")\n");
        }

        let mut active_effects = 0usize;
        for &eid in &block.effects {
            let Some(eff) = mid.effects.get(eid.index()) else {
                continue;
            };
            if matches!(eff, EffectOp::Nop) {
                continue;
            }
            active_effects += 1;
            out.push_str("  ");
            fmt_effect(&mut out, mid, info, view, eff);
            if let Some(Some(origin)) = mid.origin_addrs.get(eid.index()) {
                let _w = write!(out, "  ; @ {}", format_address(*origin));
            }
            out.push('\n');
        }

        out.push_str("  ");
        let term_label = fmt_terminator(&mut out, mid, &block.term);
        out.push('\n');

        summaries.push(MidBlockSummary {
            id: block.id.0,
            start_addr: format_hex_u64(block.origin_range.start),
            end_addr: format_hex_u64(block.origin_range.end),
            phi_count: block.phis.len(),
            effect_count: active_effects,
            terminator: term_label,
            successors: block.term.successors().into_iter().map(|b| b.0).collect(),
        });
    }

    FormattedMidFunc {
        text: out,
        blocks: summaries,
    }
}

fn fmt_effect(
    out: &mut String,
    mid: &MidFunc,
    info: &gndli_sleigh::IsaInfo,
    view: &ProgramView,
    eff: &EffectOp,
) {
    match eff {
        EffectOp::Assign { dst, expr } => {
            let _w = write!(out, "{dst} = ");
            fmt_expr(out, mid, *expr, 0);
        }
        EffectOp::Load {
            dst,
            space,
            addr,
            size,
            mem,
            volatile,
        } => {
            let sp = info.space(*space).map_or("ram", |s| s.name.as_str());
            let vol = if *volatile { " volatile" } else { "" };
            let _w = write!(out, "{dst} = load{vol} {sp}[");
            fmt_expr(out, mid, *addr, 0);
            let _w = write!(out, "]:{size} ({mem})");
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
            let sp = info.space(*space).map_or("ram", |s| s.name.as_str());
            let vol = if *volatile { " volatile" } else { "" };
            let _w = write!(out, "{out_mem} = store{vol} {sp}[");
            fmt_expr(out, mid, *addr, 0);
            let _w = write!(out, "]:{size} <- ");
            fmt_expr(out, mid, *val, 0);
            let _w = write!(out, " ({in_mem})");
        }
        EffectOp::Call {
            target,
            args,
            rets,
            in_mem,
            out_mem,
        } => {
            if !rets.is_empty() {
                for (i, r) in rets.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let _w = write!(out, "{r}");
                }
                out.push_str(", ");
            }
            let _w = write!(out, "{out_mem} = call ");
            match target {
                CallTarget::Direct(addr) => {
                    if let Some(func) = view.function_at(*addr) {
                        out.push_str(&func.name);
                    } else if let Some(sym) = view.symbols_at(*addr).first() {
                        out.push_str(&sym.name);
                    } else {
                        out.push_str(&format_address(*addr));
                    }
                }
                CallTarget::Indirect(expr) => {
                    out.push('[');
                    fmt_expr(out, mid, *expr, 0);
                    out.push(']');
                }
            }
            out.push('(');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_expr(out, mid, *a, 0);
            }
            let _w = write!(out, ") ({in_mem})");
        }
        EffectOp::CallOther {
            user_op,
            args,
            dst,
            in_mem,
            out_mem,
        } => {
            if let Some(d) = dst {
                let _w = write!(out, "{d}, ");
            }
            let op_name = info.user_op_name(*user_op).unwrap_or("unknown_userop");
            let _w = write!(out, "{out_mem} = callother {op_name}(");
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                fmt_expr(out, mid, *a, 0);
            }
            let _w = write!(out, ") ({in_mem})");
        }
        EffectOp::StoreSlot {
            slot,
            offset,
            size,
            val,
        } => {
            let _w = write!(out, "store_slot {slot}+{offset}:{size} <- ");
            fmt_expr(out, mid, *val, 0);
        }
        EffectOp::LoadSlot {
            dst,
            slot,
            offset,
            size,
        } => {
            let _w = write!(out, "{dst} = load_slot {slot}+{offset}:{size}");
        }
        EffectOp::Nop => out.push_str("nop"),
    }
}

fn fmt_terminator(out: &mut String, mid: &MidFunc, term: &Terminator) -> &'static str {
    match term {
        Terminator::Return(vals) => {
            out.push_str("return");
            if !vals.is_empty() {
                out.push(' ');
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    fmt_expr(out, mid, *v, 0);
                }
            }
            "return"
        }
        Terminator::Jump(bb) => {
            let _w = write!(out, "jump {bb}");
            "jump"
        }
        Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } => {
            out.push_str("branch ");
            fmt_expr(out, mid, *cond, 0);
            let _w = write!(out, " ? {then_bb} : {else_bb}");
            "branch"
        }
        Terminator::Switch {
            val,
            cases,
            default,
        } => {
            out.push_str("switch ");
            fmt_expr(out, mid, *val, 0);
            out.push_str(" [");
            for (i, (k, bb)) in cases.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _w = write!(out, "{k:#x} => {bb}");
            }
            let _w = write!(out, ", _ => {default}]");
            "switch"
        }
        Terminator::Indirect(expr) => {
            out.push_str("indirect [");
            fmt_expr(out, mid, *expr, 0);
            out.push(']');
            "indirect"
        }
        Terminator::Trap(reason) => {
            let _w = write!(out, "trap({reason:?})");
            "trap"
        }
    }
}

fn fmt_expr(out: &mut String, mid: &MidFunc, id: ExprId, depth: usize) {
    if depth >= MAX_EXPR_FMT_DEPTH {
        let _w = write!(out, "{id}");
        return;
    }
    let Some(expr) = mid.exprs.get(id.index()) else {
        let _w = write!(out, "<invalid {id}>");
        return;
    };
    let next = depth + 1;
    match expr {
        PureExpr::Const { bits, value } => {
            let _w = write!(out, "{value:#x}:i{bits}");
        }
        PureExpr::Value(v) => {
            let _w = write!(out, "{v}");
        }
        PureExpr::Unary { op, arg, .. } => {
            let _w = write!(out, "{op:?}(");
            fmt_expr(out, mid, *arg, next);
            out.push(')');
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            out.push('(');
            fmt_expr(out, mid, *lhs, next);
            let _w = write!(out, " {op:?} ");
            fmt_expr(out, mid, *rhs, next);
            out.push(')');
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            out.push('(');
            fmt_expr(out, mid, *cond, next);
            out.push_str(" ? ");
            fmt_expr(out, mid, *then_val, next);
            out.push_str(" : ");
            fmt_expr(out, mid, *else_val, next);
            out.push(')');
        }
        PureExpr::Extract { low_bit, bits, src } => {
            out.push_str("extract(");
            fmt_expr(out, mid, *src, next);
            let _w = write!(out, ", {low_bit}, {bits})");
        }
        PureExpr::Insert {
            low_bit, dst, src, ..
        } => {
            out.push_str("insert(");
            fmt_expr(out, mid, *dst, next);
            out.push_str(", ");
            fmt_expr(out, mid, *src, next);
            let _w = write!(out, ", {low_bit})");
        }
        PureExpr::Concat { hi, lo, .. } => {
            out.push_str("concat(");
            fmt_expr(out, mid, *hi, next);
            out.push_str(", ");
            fmt_expr(out, mid, *lo, next);
            out.push(')');
        }
        PureExpr::Cast { bits, kind, src } => {
            let _w = write!(out, "{kind:?}:i{bits}(");
            fmt_expr(out, mid, *src, next);
            out.push(')');
        }
        PureExpr::AddrOf { slot, .. } => {
            let _w = write!(out, "&{slot}");
        }
        PureExpr::GlobalAddr { addr, .. } => {
            let _w = write!(out, "@{}", format_address(*addr));
        }
        PureExpr::PtrAdd {
            base,
            index,
            stride,
            ..
        } => {
            out.push_str("ptr_add(");
            fmt_expr(out, mid, *base, next);
            out.push_str(", ");
            fmt_expr(out, mid, *index, next);
            let _w = write!(out, " * {stride})");
        }
        PureExpr::PtrSub { base, offset, .. } => {
            out.push_str("ptr_sub(");
            fmt_expr(out, mid, *base, next);
            let _w = write!(out, ", {offset})");
        }
        PureExpr::FieldAccess {
            base,
            field_name,
            field_offset,
            ..
        } => {
            out.push('&');
            fmt_expr(out, mid, *base, next);
            let _w = write!(out, "->{field_name}(+{field_offset})");
        }
        PureExpr::Unknown { bits, reason } => {
            let _w = write!(out, "unknown:i{bits}({reason:?})");
        }
    }
}
