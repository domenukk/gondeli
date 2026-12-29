//! Deterministic token/byte response budgets, typed middle-out truncation via
//! [`llm_tool::TruncationPolicy`], and cursor pagination.

use llm_tool::{TruncationAlignment, TruncationPolicy};
use serde::{Deserialize, Serialize};
// HYGIENE: compat shim for legacy `truncate_json_value` tests (`audit_regressions`, `offline_agent`, `w6_agent_regressions`).
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::error::AgentError;
mod ser;

use crate::sanitize::{OutputSanitization, encode_typed_json};
use ser::serialize_to_budget_node;

/// Default maximum serialized response payload in UTF-8 bytes (`16 KiB`).
pub const DEFAULT_MAX_BYTES: usize = 16_384;

/// Absolute hard ceiling on serialized response payload in UTF-8 bytes (`256 KiB`).
pub const HARD_MAX_BYTES: usize = 262_144;

/// Minimum byte length required to emit the compact `{"truncated":true}` sentinel.
const MIN_TRUNCATED_SENTINEL_BYTES: usize = 18;

/// Minimum byte length required to emit the empty-object `{}` sentinel.
const MIN_EMPTY_OBJECT_BYTES: usize = 2;

/// Minimum byte budget where middle-out truncation markers fit meaningfully.
const MIDDLE_OUT_MIN_BUDGET: usize = 64;

/// Byte-budget policy enforced on every MCP tool response.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseBudget {
    /// Default byte cap used when a caller omits `max_bytes`.
    pub default_max_bytes: usize,
    /// Hard upper bound clamping caller-supplied `max_bytes`.
    pub hard_max_bytes: usize,
}

impl Default for ResponseBudget {
    fn default() -> Self {
        Self {
            default_max_bytes: DEFAULT_MAX_BYTES,
            hard_max_bytes: HARD_MAX_BYTES,
        }
    }
}

impl ResponseBudget {
    /// Construct a new [`ResponseBudget`] (ensuring `default_max_bytes <= hard_max_bytes`).
    #[must_use]
    pub const fn new(default_max_bytes: usize, hard_max_bytes: usize) -> Self {
        let hard = if hard_max_bytes == 0 {
            1
        } else {
            hard_max_bytes
        };
        let def = if default_max_bytes == 0 {
            1
        } else if default_max_bytes > hard {
            hard
        } else {
            default_max_bytes
        };
        Self {
            default_max_bytes: def,
            hard_max_bytes: hard,
        }
    }

    /// Resolve the effective byte cap for an optional caller-requested `max_bytes`.
    #[must_use]
    pub const fn resolve(&self, requested: Option<usize>) -> usize {
        let raw = match requested {
            Some(v) => v,
            None => self.default_max_bytes,
        };
        if raw == 0 {
            1
        } else if raw > self.hard_max_bytes {
            self.hard_max_bytes
        } else {
            raw
        }
    }
}

/// Paginated slice returned by listing tools.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Page<T> {
    /// Items in this page in deterministic order.
    pub items: Vec<T>,
    /// Total number of matching items across all pages.
    pub total: usize,
    /// Opaque deterministic cursor for the next page, if more items remain.
    pub next_cursor: Option<String>,
    /// `true` when additional items remain after this page (or budget truncated the page).
    pub truncated: bool,
}

/// Parse an opaque pagination cursor into a zero-based item offset.
pub fn parse_cursor(cursor: Option<&str>) -> Result<usize, AgentError> {
    match cursor {
        None | Some("") => Ok(0),
        Some(raw) => raw.trim().parse::<usize>().map_err(|_err| {
            AgentError::InvalidArgument(format!("invalid pagination cursor `{raw}`"))
        }),
    }
}

/// Deterministically slice `all` according to `cursor` and `limit` (clamped to `1..=max_limit`).
pub fn paginate<T: Clone>(
    all: &[T],
    cursor: Option<&str>,
    limit: Option<usize>,
    default_limit: usize,
    max_limit: usize,
) -> Result<Page<T>, AgentError> {
    let offset = parse_cursor(cursor)?;
    let eff_limit = limit.unwrap_or(default_limit).clamp(1, max_limit.max(1));
    let total = all.len();
    if offset >= total {
        return Ok(Page {
            items: Vec::new(),
            total,
            next_cursor: None,
            truncated: false,
        });
    }
    let end = offset.saturating_add(eff_limit).min(total);
    let has_more = end < total;
    Ok(Page {
        items: all[offset..end].to_vec(),
        total,
        next_cursor: if has_more {
            Some(end.to_string())
        } else {
            None
        },
        truncated: has_more,
    })
}

/// Truncate plain text to at most `max_bytes` UTF-8 bytes using [`llm_tool::TruncationPolicy`]
/// middle-out line-boundary elision when the budget allows head+tail preservation, falling back
/// to a UTF-8 char-boundary ellipsis for very small budgets.
#[must_use]
pub fn truncate_text_middle_out(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes >= MIDDLE_OUT_MIN_BUDGET {
        let policy =
            TruncationPolicy::new(max_bytes).with_alignment(TruncationAlignment::LineBoundary);
        let truncated = policy.truncate(text);
        if truncated.len() <= max_bytes {
            return truncated.into_owned();
        }
    }
    truncate_str_bytes(text, max_bytes)
}

fn truncate_str_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    const ELLIPSIS: &str = "...";
    if max_bytes <= ELLIPSIS.len() {
        let mut end = max_bytes.min(s.len());
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        return s[..end].to_string();
    }
    let keep = max_bytes - ELLIPSIS.len();
    let mut end = keep.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + ELLIPSIS.len());
    out.push_str(&s[..end]);
    out.push_str(ELLIPSIS);
    out
}

/// Keys that carry large primary text payloads and should be shortened first.
const SHRINK_STRING_KEYS: &[&str] = &[
    "source",
    "header",
    "code",
    "c_code",
    "rs_code",
    "text",
    "uart",
    "stdout",
    "stderr",
    "linker_script",
    "ascii",
    "hex",
    "rewritten_hex",
    "bps_hex",
    "ips_hex",
];

/// Keys that carry secondary arrays that can be trimmed before shrinking primary items.
const SHRINK_ARRAY_KEYS: &[&str] = &[
    "source_map",
    "spans",
    "diagnostics",
    "lines",
    "slices",
    "instructions",
    "rows",
    "findings",
    "evidence",
    "witnesses",
    "suspicious_strings",
    "imports",
    "top_functions",
    "entry_points",
    "remaining_selectors",
    "items",
    "hits",
    "results",
    "entries",
    "candidates",
];

/// Keys kept longest when shedding overflow fields under very tight budgets.
const PRESERVE_KEYS: &[&str] = &[
    "truncated",
    "ok",
    "error",
    "code",
    "hint",
    "isError",
    "total",
    "next_cursor",
    "revision",
    "count",
    "items",
];

/// Encode any strongly-typed `T: Serialize` under `max_bytes`, `compact`, and `sanitization`.
///
/// Fast path: encodes directly via [`encode_typed_json`] and returns immediately when
/// `encoded.len() <= max_bytes`. Slow path: builds a typed `BudgetNode` tree, trims arrays
/// (adjusting pagination `next_cursor` cleanly), applies middle-out line-boundary truncation via
/// [`TruncationPolicy`] to oversized text fields, sheds non-essential fields if needed, and
/// guarantees `output.len() <= max_bytes` (down to `1` byte).
pub fn encode_budgeted_typed<T: Serialize + ?Sized>(
    value: &T,
    max_bytes: usize,
    compact: bool,
    sanitization: OutputSanitization,
) -> Result<String, AgentError> {
    let encoded = encode_typed_json(value, compact, sanitization)?;
    if encoded.len() <= max_bytes {
        return Ok(encoded);
    }
    let sanitize_tokens = !matches!(sanitization, OutputSanitization::Raw);
    let node = serialize_to_budget_node(value, compact, sanitize_tokens)?;
    let truncated = truncate_budget_node(node, max_bytes);
    let json = truncated.to_json_string();
    match sanitization {
        OutputSanitization::Quarantine => {
            let policy =
                TruncationPolicy::new(max_bytes).with_alignment(TruncationAlignment::LineBoundary);
            Ok(policy.truncate_quarantined(&json))
        }
        OutputSanitization::SanitizeTokens | OutputSanitization::Raw => Ok(json),
    }
}

/// Encode a typed payload inside a JSON-RPC outer envelope built by `build_envelope`, ensuring
/// the inner payload is always `<= max_bytes` AND whenever `max_bytes` can hold the envelope +
/// minimal sentinel, the **entire** serialized JSON-RPC line fits within `max_bytes`.
pub fn encode_budgeted_envelope_typed<T, F>(
    value: &T,
    max_bytes: usize,
    compact: bool,
    sanitization: OutputSanitization,
    build_envelope: F,
) -> Result<String, AgentError>
where
    T: Serialize + ?Sized,
    F: Fn(String) -> String,
{
    let inner_text = encode_budgeted_typed(value, max_bytes, compact, sanitization)?;
    let full = build_envelope(inner_text);
    if full.len() <= max_bytes {
        return Ok(full);
    }

    let empty_env_len = build_envelope(String::new()).len();
    let min_sentinel_env = build_envelope("{\"truncated\":true}".to_string());
    if min_sentinel_env.len() <= max_bytes {
        let mut lo = MIN_TRUNCATED_SENTINEL_BYTES;
        let mut hi = max_bytes.saturating_sub(empty_env_len).max(lo);
        let mut best = min_sentinel_env;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            let cand_text = encode_budgeted_typed(value, mid, compact, sanitization)?;
            let cand_env = build_envelope(cand_text);
            if cand_env.len() <= max_bytes {
                best = cand_env;
                if mid == hi {
                    break;
                }
                lo = mid + 1;
            } else if mid == 0 {
                break;
            } else {
                hi = mid - 1;
            }
        }
        return Ok(best);
    }

    Ok(full)
}

/// Pure-Rust typed JSON node tree used solely on the slow budget-truncation path.
#[derive(Clone, Debug)]
pub(super) enum BudgetNode {
    Null,
    Bool(bool),
    Number(String),
    Str(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
}

impl BudgetNode {
    pub(super) fn is_empty_field(&self) -> bool {
        match self {
            Self::Null => true,
            Self::Array(items) => items.is_empty(),
            Self::Object(entries) => entries.is_empty(),
            Self::Bool(_) | Self::Number(_) | Self::Str(_) => false,
        }
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => out.push_str(n),
            Self::Str(s) => {
                if let Ok(encoded) = serde_json::to_string(s) {
                    out.push_str(&encoded);
                } else {
                    out.push_str("\"\"");
                }
            }
            Self::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (idx, (k, v)) in entries.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    if let Ok(k_enc) = serde_json::to_string(k) {
                        out.push_str(&k_enc);
                    } else {
                        out.push_str("\"\"");
                    }
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }

    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn byte_len(&self) -> usize {
        self.to_json_string().len()
    }
}

fn obj_get<'a>(entries: &'a [(String, BudgetNode)], key: &str) -> Option<&'a BudgetNode> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn obj_set(entries: &mut Vec<(String, BudgetNode)>, key: &str, value: BudgetNode) {
    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == key) {
        *existing = value;
    } else {
        entries.push((key.to_string(), value));
    }
}

fn obj_remove(entries: &mut Vec<(String, BudgetNode)>, key: &str) -> Option<BudgetNode> {
    let pos = entries.iter().position(|(k, _)| k == key)?;
    Some(entries.remove(pos).1)
}

fn obj_byte_len(entries: &[(String, BudgetNode)]) -> usize {
    let mut out = String::new();
    out.push('{');
    for (idx, (k, v)) in entries.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if let Ok(k_enc) = serde_json::to_string(k) {
            out.push_str(&k_enc);
        }
        out.push(':');
        v.write_json(&mut out);
    }
    out.push('}');
    out.len()
}

fn truncate_budget_node(mut node: BudgetNode, max_bytes: usize) -> BudgetNode {
    if node.byte_len() <= max_bytes {
        return node;
    }
    if max_bytes == 0 {
        return BudgetNode::Null;
    }

    match &mut node {
        BudgetNode::Object(entries) => {
            obj_set(entries, "truncated", BudgetNode::Bool(true));

            for &key in SHRINK_ARRAY_KEYS {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                shrink_array_field(entries, key, max_bytes);
            }

            let other_array_keys: Vec<String> = entries
                .iter()
                .filter(|(k, v)| {
                    matches!(v, BudgetNode::Array(_)) && !SHRINK_ARRAY_KEYS.contains(&k.as_str())
                })
                .map(|(k, _)| k.clone())
                .collect();
            for key in other_array_keys {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                shrink_array_field(entries, &key, max_bytes);
            }

            for &key in SHRINK_STRING_KEYS {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                shrink_string_field(entries, key, max_bytes);
            }

            let nested_keys: Vec<String> = entries
                .iter()
                .filter(|(k, v)| {
                    matches!(v, BudgetNode::Str(_) | BudgetNode::Object(_)) && k != "truncated"
                })
                .map(|(k, _)| k.clone())
                .collect();
            for key in nested_keys {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                if matches!(obj_get(entries, &key), Some(BudgetNode::Str(_))) {
                    shrink_string_field(entries, &key, max_bytes);
                } else if matches!(obj_get(entries, &key), Some(BudgetNode::Object(_))) {
                    let current_len = obj_byte_len(entries);
                    if let Some(child) = obj_remove(entries, &key) {
                        let child_len = child.byte_len();
                        let overhead = current_len.saturating_sub(child_len);
                        let child_budget = max_bytes
                            .saturating_sub(overhead)
                            .max(MIN_EMPTY_OBJECT_BYTES);
                        let shrunk = truncate_budget_node(child, child_budget);
                        obj_set(entries, &key, shrunk);
                    }
                }
            }

            loop {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                let drop_key = entries
                    .iter()
                    .filter(|(k, _)| !PRESERVE_KEYS.contains(&k.as_str()))
                    .max_by(|(ka, va), (kb, vb)| {
                        va.byte_len().cmp(&vb.byte_len()).then_with(|| ka.cmp(kb))
                    })
                    .map(|(k, _)| k.clone());
                match drop_key {
                    Some(k) => {
                        let _rem = obj_remove(entries, &k);
                    }
                    None => break,
                }
            }

            loop {
                if obj_byte_len(entries) <= max_bytes {
                    return node;
                }
                let drop_key = entries
                    .iter()
                    .filter(|(k, _)| k.as_str() != "truncated")
                    .max_by(|(ka, va), (kb, vb)| {
                        va.byte_len().cmp(&vb.byte_len()).then_with(|| ka.cmp(kb))
                    })
                    .map(|(k, _)| k.clone());
                match drop_key {
                    Some(k) => {
                        let _rem = obj_remove(entries, &k);
                    }
                    None => break,
                }
            }

            if obj_byte_len(entries) <= max_bytes {
                return node;
            }
        }
        BudgetNode::Array(arr) => {
            let mut lo = 0usize;
            let mut hi = arr.len();
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if BudgetNode::Array(arr[..mid].to_vec()).byte_len() <= max_bytes {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            arr.truncate(lo);
            if node.byte_len() <= max_bytes {
                return node;
            }
        }
        BudgetNode::Str(s) => {
            let mut lo = 0usize;
            let mut hi = s.len().min(max_bytes);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                let cand = BudgetNode::Str(truncate_text_middle_out(s, mid));
                if cand.byte_len() <= max_bytes {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let cand = BudgetNode::Str(truncate_text_middle_out(s, lo));
            if cand.byte_len() <= max_bytes {
                return cand;
            }
        }
        BudgetNode::Null | BudgetNode::Bool(_) | BudgetNode::Number(_) => {}
    }

    if max_bytes >= MIN_TRUNCATED_SENTINEL_BYTES {
        BudgetNode::Object(vec![("truncated".to_string(), BudgetNode::Bool(true))])
    } else if max_bytes >= MIN_EMPTY_OBJECT_BYTES {
        BudgetNode::Object(Vec::new())
    } else {
        BudgetNode::Number("0".to_string())
    }
}

fn shrink_array_field(entries: &mut Vec<(String, BudgetNode)>, key: &str, max_bytes: usize) {
    let Some(BudgetNode::Array(orig)) = obj_remove(entries, key) else {
        return;
    };
    let orig_len = orig.len();
    if orig_len == 0 {
        obj_set(entries, key, BudgetNode::Array(orig));
        return;
    }

    let base_offset = if key == "items"
        && (obj_get(entries, "next_cursor").is_some() || obj_get(entries, "total").is_some())
    {
        match obj_get(entries, "next_cursor") {
            Some(BudgetNode::Str(nc)) => match nc.trim().parse::<usize>() {
                Ok(end) => end.checked_sub(orig_len),
                Err(_err) => None,
            },
            Some(BudgetNode::Null) | None => match obj_get(entries, "total") {
                Some(BudgetNode::Number(n)) => match n.parse::<usize>() {
                    Ok(tot) => tot.checked_sub(orig_len),
                    Err(_err) => None,
                },
                _ => None,
            },
            _ => None,
        }
    } else {
        None
    };
    let saved_cursor = base_offset.and_then(|_| obj_get(entries, "next_cursor").cloned());

    let mut prefix: Vec<usize> = Vec::with_capacity(orig_len + 1);
    prefix.push(0);
    for (idx, item) in orig.iter().enumerate() {
        let len = item.byte_len();
        let sep = usize::from(idx > 0);
        let prev = prefix[idx];
        prefix.push(prev.saturating_add(len).saturating_add(sep));
    }

    obj_set(entries, key, BudgetNode::Array(Vec::new()));
    let base_overhead = obj_byte_len(entries);
    let saved_cursor_len = saved_cursor.as_ref().map_or(0, BudgetNode::byte_len);

    let mut lo = 0usize;
    let mut hi = orig_len;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let cursor_delta = if let Some(base) = base_offset {
            let new_len = if mid < orig_len {
                base.saturating_add(mid).to_string().len().saturating_add(2)
            } else {
                saved_cursor.as_ref().map_or(4, BudgetNode::byte_len)
            };
            let key_extra = if saved_cursor.is_none() {
                "\"next_cursor\":,".len()
            } else {
                0
            };
            (base_overhead.saturating_add(key_extra) + new_len).saturating_sub(saved_cursor_len)
        } else {
            base_overhead
        };
        if cursor_delta.saturating_add(prefix[mid]) <= max_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    while lo > 0 {
        if let Some(base) = base_offset {
            let nc = if lo < orig_len {
                BudgetNode::Str(base.saturating_add(lo).to_string())
            } else {
                saved_cursor.clone().unwrap_or(BudgetNode::Null)
            };
            obj_set(entries, "next_cursor", nc);
        }
        obj_set(entries, key, BudgetNode::Array(orig[..lo].to_vec()));
        if obj_byte_len(entries) <= max_bytes {
            break;
        }
        lo -= 1;
    }
    if let Some(base) = base_offset {
        let nc = if lo == 0 {
            obj_set(entries, "truncated", BudgetNode::Bool(true));
            BudgetNode::Null
        } else if lo < orig_len {
            BudgetNode::Str(base.saturating_add(lo).to_string())
        } else {
            saved_cursor.unwrap_or(BudgetNode::Null)
        };
        obj_set(entries, "next_cursor", nc);
    }
    obj_set(
        entries,
        key,
        BudgetNode::Array(orig.into_iter().take(lo).collect()),
    );
}

fn shrink_string_field(entries: &mut Vec<(String, BudgetNode)>, key: &str, max_bytes: usize) {
    let Some(BudgetNode::Str(orig)) = obj_remove(entries, key) else {
        return;
    };
    let mut lo = 0usize;
    let mut hi = orig.len().min(max_bytes);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        obj_set(
            entries,
            key,
            BudgetNode::Str(truncate_text_middle_out(&orig, mid)),
        );
        if obj_byte_len(entries) <= max_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    obj_set(
        entries,
        key,
        BudgetNode::Str(truncate_text_middle_out(&orig, lo)),
    );
}

/// Truncate a legacy JSON value in place so its compact UTF-8 JSON encoding is
/// **guaranteed** to be `<= max_bytes` bytes (even on tiny budgets down to `1` byte).
///
/// New typed callers should prefer [`encode_budgeted_typed`].
#[must_use]
// HYGIENE: compat shim for legacy Value truncation tests (`audit_regressions`, `offline_agent`, `w6_agent_regressions`).
pub fn truncate_json_value(value: JsonValue, max_bytes: usize) -> JsonValue {
    let node = json_value_to_budget_node(value);
    let shrunk = truncate_budget_node(node, max_bytes);
    budget_node_to_json_value(shrunk)
}

// HYGIENE: internal adapter for compat `truncate_json_value`.
fn json_value_to_budget_node(val: JsonValue) -> BudgetNode {
    match val {
        JsonValue::Null => BudgetNode::Null,
        JsonValue::Bool(b) => BudgetNode::Bool(b),
        JsonValue::Number(n) => BudgetNode::Number(n.to_string()),
        JsonValue::String(s) => BudgetNode::Str(s),
        JsonValue::Array(items) => {
            BudgetNode::Array(items.into_iter().map(json_value_to_budget_node).collect())
        }
        JsonValue::Object(map) => BudgetNode::Object(
            map.into_iter()
                .map(|(k, v)| (k, json_value_to_budget_node(v)))
                .collect(),
        ),
    }
}

// HYGIENE: internal adapter for compat `truncate_json_value`.
fn budget_node_to_json_value(node: BudgetNode) -> JsonValue {
    match node {
        BudgetNode::Null => JsonValue::Null,
        BudgetNode::Bool(b) => JsonValue::Bool(b),
        BudgetNode::Number(n) => n
            .parse::<JsonNumber>()
            .map(JsonValue::Number)
            .unwrap_or_else(|_| JsonValue::Number(JsonNumber::from(0))),
        BudgetNode::Str(s) => JsonValue::String(s),
        BudgetNode::Array(items) => {
            JsonValue::Array(items.into_iter().map(budget_node_to_json_value).collect())
        }
        BudgetNode::Object(entries) => {
            let mut map = JsonMap::with_capacity(entries.len());
            for (k, v) in entries {
                let _prev = map.insert(k, budget_node_to_json_value(v));
            }
            JsonValue::Object(map)
        }
    }
}
