//! Universal MCP-boundary output sanitization and lossless `Deflate-D` typed JSON encoding.
//!
//! Powered by `md-tmpl` (`strip_invisible_str`, `sanitize_untrusted_str`, `fence_str`) and
//! `llm-tool` (`neutralize_delimiters`, `quarantine_tool_output`, `ToolEffect`, `ToolProvenance`,
//! `TruncationPolicy`). Sanitization is applied exclusively at the MCP JSON-RPC response boundary
//! (`tools/call`, `resources/read`, and `prompts/get`). It never mutates `ProgramDb`, CLI stdout,
//! or exported C/Rust files.

pub use llm_tool::{ToolEffect, ToolProvenance, TruncationPolicy};
pub use md_tmpl::fence_str;
use serde::{Deserialize, Serialize};
// HYGIENE: compat boundary for `sanitize_json_value` tested by `tests/v2_apex_agent.rs`.
use serde_json::{Map as JsonMap, Value as JsonValue};

mod encoder;

pub use encoder::encode_typed_json;

/// Policy governing boundary sanitization of MCP responses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputSanitization {
    /// Strip dangerous control/bidi/zero-width/tag scalars and neutralize prompt-injection
    /// delimiter tokens (`<` -> `&lt;` inside delimiter tags). Default for MCP.
    #[default]
    SanitizeTokens,
    /// Neutralize delimiter tokens and wrap outputs in `<tool_output_quarantine>`.
    Quarantine,
    /// Leave strings unmodified (internal CLI/FFI use only; never the MCP default).
    #[serde(alias = "none")]
    Raw,
}

impl OutputSanitization {
    /// Convert this policy into the corresponding [`llm_tool::OutputSanitization`].
    #[must_use]
    pub const fn to_llm_tool(self) -> llm_tool::OutputSanitization {
        match self {
            Self::SanitizeTokens => llm_tool::OutputSanitization::SanitizeTokens,
            Self::Quarantine => llm_tool::OutputSanitization::Quarantine,
            Self::Raw => llm_tool::OutputSanitization::None,
        }
    }

    /// Construct from an [`llm_tool::OutputSanitization`] policy.
    #[must_use]
    pub const fn from_llm_tool(policy: llm_tool::OutputSanitization) -> Self {
        match policy {
            llm_tool::OutputSanitization::None => Self::Raw,
            llm_tool::OutputSanitization::SanitizeTokens => Self::SanitizeTokens,
            llm_tool::OutputSanitization::Quarantine
            | llm_tool::OutputSanitization::SanitizeTagged(_)
            | llm_tool::OutputSanitization::SanitizeWithNotice { .. } => Self::Quarantine,
        }
    }
}

/// Comma-separated extra XML delimiter tags passed into `md_tmpl::sanitize_untrusted_str`.
///
/// Note: bare `"sys"` is intentionally excluded because `#include <sys/types.h>` is standard C;
/// Llama-style `<<SYS>>` / `<</SYS>>` blocks are handled separately.
pub const GONDELI_EXTRA_TAGS: &str = "system_message,function_response,user_request,instructions,\
system,assistant,user,developer,tool_result,tool_use,function_call,thought";

const DELIMITER_TAGS: &[&str] = &[
    "system_message",
    "tool_response",
    "tool_call",
    "function_response",
    "user_request",
    "instructions",
    "system",
    "assistant",
    "user",
    "developer",
    "tool_result",
    "tool_use",
    "function_call",
    "think",
    "thought",
];

/// Bounded fixed-point pass cap when neutralizing nested or obfuscated delimiters.
const MAX_FIXED_POINT_PASSES: usize = 8;

/// Extra scalars stripped in addition to [`md_tmpl::strip_invisible_str`] (which preserves
/// `\r`, `\x0B`, `\x0C`, `U+0085`, `U+2028`, `U+2029`, `U+2800`, and emoji-context `U+FE0F`).
#[inline]
const fn is_extra_stripped_scalar(ch: char) -> bool {
    matches!(
        ch,
        '\r' | '\u{000B}'
            | '\u{000C}'
            | '\u{0085}'
            | '\u{200D}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{2800}'
            | '\u{FE0F}'
    )
}

/// Fold NFKC fullwidth/small-form variants, angle/bracket/pipe/slash confusables, and
/// Cyrillic/Greek homoglyphs to lowercase ASCII for delimiter detection.
#[inline]
fn fold_confusable(ch: char) -> char {
    let cp = ch as u32;
    if (0xFF01..=0xFF5E).contains(&cp) {
        return char::from_u32(cp - 0xFEE0)
            .unwrap_or(ch)
            .to_ascii_lowercase();
    }
    match ch {
        '\u{FE64}' | '\u{2039}' | '\u{2329}' | '\u{27E8}' | '\u{3008}' | '\u{276C}'
        | '\u{276E}' | '\u{27EA}' | '\u{02C2}' => '<',
        '\u{FE65}' | '\u{203A}' | '\u{232A}' | '\u{27E9}' | '\u{3009}' | '\u{276D}'
        | '\u{276F}' | '\u{27EB}' | '\u{02C3}' => '>',
        '\u{01C0}' | '\u{2223}' | '\u{23D0}' | '\u{2502}' | '\u{2758}' | '\u{FFE8}' => '|',
        '\u{2044}' | '\u{2215}' | '\u{29F8}' | '\u{FE68}' => '/',
        '\u{3010}' | '\u{27E6}' | '\u{301A}' | '\u{FE5D}' => '[',
        '\u{3011}' | '\u{27E7}' | '\u{301B}' | '\u{FE5E}' => ']',
        '\u{FE66}' => '=',
        '\u{FE55}' => ':',
        '\u{FE4D}'..='\u{FE4F}' | '\u{FE33}' => '_',
        '\u{0410}' | '\u{0430}' | '\u{0391}' | '\u{03B1}' => 'a',
        '\u{0421}' | '\u{0441}' | '\u{03F2}' | '\u{03F9}' => 'c',
        '\u{0500}' | '\u{0501}' => 'd',
        '\u{0415}' | '\u{0435}' | '\u{0395}' | '\u{03B5}' => 'e',
        '\u{0406}' | '\u{0456}' | '\u{0399}' | '\u{03B9}' | '\u{0131}' => 'i',
        '\u{041A}' | '\u{043A}' | '\u{039A}' | '\u{03BA}' => 'k',
        '\u{041C}' | '\u{043C}' | '\u{039C}' => 'm',
        '\u{0377}' | '\u{03BD}' => 'n',
        '\u{041E}' | '\u{043E}' | '\u{039F}' | '\u{03BF}' => 'o',
        '\u{0420}' | '\u{0440}' | '\u{03A1}' | '\u{03C1}' => 'r',
        '\u{0405}' | '\u{0455}' | '\u{017F}' => 's',
        '\u{0422}' | '\u{0442}' | '\u{03A4}' | '\u{03C4}' => 't',
        '\u{0423}' | '\u{0443}' | '\u{03A5}' | '\u{03C5}' => 'y',
        '\u{0425}' | '\u{0445}' | '\u{03A7}' | '\u{03C7}' => 'x',
        '\u{041D}' | '\u{043D}' | '\u{0397}' | '\u{0570}' => 'h',
        '\u{0412}' | '\u{0392}' => 'b',
        '\u{0428}' => 'w',
        '\u{0417}' => '3',
        other if other.is_ascii() => other.to_ascii_lowercase(),
        other => other,
    }
}

struct FoldedChar {
    start: usize,
    end: usize,
    folded: char,
}

fn build_folded_chars(input: &str) -> Vec<FoldedChar> {
    let mut out = Vec::with_capacity(input.len());
    for (start, ch) in input.char_indices() {
        let end = start + ch.len_utf8();
        if ch == '\u{00AB}' {
            out.push(FoldedChar {
                start,
                end,
                folded: '<',
            });
            out.push(FoldedChar {
                start,
                end,
                folded: '<',
            });
        } else if ch == '\u{00BB}' {
            out.push(FoldedChar {
                start,
                end,
                folded: '>',
            });
            out.push(FoldedChar {
                start,
                end,
                folded: '>',
            });
        } else {
            out.push(FoldedChar {
                start,
                end,
                folded: fold_confusable(ch),
            });
        }
    }
    out
}

fn skip_ws(chars: &[FoldedChar], mut idx: usize) -> usize {
    while chars.get(idx).is_some_and(|c| c.folded.is_whitespace()) {
        idx += 1;
    }
    idx
}

fn matches_word(chars: &[FoldedChar], start: usize, word: &str) -> Option<usize> {
    let mut idx = start;
    for expected in word.chars() {
        if chars.get(idx)?.folded != expected {
            return None;
        }
        idx += 1;
    }
    Some(idx)
}

fn delimiter_replacement_at(chars: &[FoldedChar], idx: usize) -> Option<&'static str> {
    match chars[idx].folded {
        '<' => {
            let mut i = skip_ws(chars, idx + 1);
            if chars.get(i).is_some_and(|c| c.folded == '|') {
                return Some("&lt;");
            }
            if chars.get(i).is_some_and(|c| c.folded == '<') {
                let mut j = skip_ws(chars, i + 1);
                if chars.get(j).is_some_and(|c| c.folded == '/') {
                    j = skip_ws(chars, j + 1);
                }
                if let Some(after) = matches_word(chars, j, "sys") {
                    let k = skip_ws(chars, after);
                    if chars.get(k).is_some_and(|c| c.folded == '>') {
                        return Some("&lt;");
                    }
                }
            }
            if chars.get(i).is_some_and(|c| c.folded == '/') {
                i = skip_ws(chars, i + 1);
            }
            for &tag in DELIMITER_TAGS {
                if let Some(after) = matches_word(chars, i, tag) {
                    let boundary = chars.get(after).map(|c| c.folded);
                    if boundary
                        .is_none_or(|c| matches!(c, '>' | '/' | '=' | ':') || c.is_whitespace())
                    {
                        return Some("&lt;");
                    }
                }
            }
            None
        }
        '|' => chars
            .get(skip_ws(chars, idx + 1))
            .is_some_and(|c| c.folded == '>')
            .then_some("&#124;"),
        '[' => {
            let mut i = skip_ws(chars, idx + 1);
            if chars.get(i).is_some_and(|c| c.folded == '/') {
                i = skip_ws(chars, i + 1);
            }
            if let Some(after) = matches_word(chars, i, "inst")
                && chars
                    .get(skip_ws(chars, after))
                    .is_some_and(|c| c.folded == ']')
            {
                return Some("&#91;");
            }
            None
        }
        _ => None,
    }
}

fn neutralize_confusables_once(input: &str) -> Option<String> {
    if !input
        .chars()
        .any(|ch| ch == '\u{00AB}' || matches!(fold_confusable(ch), '<' | '[' | '|'))
    {
        return None;
    }
    let chars = build_folded_chars(input);
    let mut out = String::with_capacity(input.len());
    let mut changed = false;
    let mut last_copy = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        let fc = &chars[i];
        if fc.start >= last_copy
            && let Some(repl) = delimiter_replacement_at(&chars, i)
        {
            out.push_str(&input[last_copy..fc.start]);
            out.push_str(repl);
            last_copy = fc.end;
            changed = true;
            while i < chars.len() && chars[i].start < last_copy {
                i += 1;
            }
            continue;
        }
        i += 1;
    }
    if !changed {
        return None;
    }
    out.push_str(&input[last_copy..]);
    Some(out)
}

fn strip_all_invisibles(input: &str) -> String {
    let stripped = md_tmpl::strip_invisible_str(input);
    if !stripped.chars().any(is_extra_stripped_scalar) {
        return stripped.into_owned();
    }
    stripped
        .chars()
        .filter(|&ch| !is_extra_stripped_scalar(ch))
        .collect()
}

/// Sanitize a single string for safe emission across the MCP boundary.
///
/// Combines [`md_tmpl::strip_invisible_str`], extra control/separator stripping, confusable-folded
/// delimiter neutralization, [`md_tmpl::sanitize_untrusted_str`] with [`GONDELI_EXTRA_TAGS`], and
/// [`llm_tool::neutralize_delimiters`] inside a bounded fixed-point loop (`<= 8` passes).
#[must_use]
pub fn sanitize_str(input: &str) -> String {
    let mut cur = strip_all_invisibles(input);
    for _ in 0..MAX_FIXED_POINT_PASSES {
        let mut changed = false;
        if let Some(folded) = neutralize_confusables_once(&cur) {
            cur = folded;
            changed = true;
        }
        let tmpl_clean = md_tmpl::sanitize_untrusted_str(&cur, GONDELI_EXTRA_TAGS);
        if tmpl_clean.as_ref() != cur.as_str() {
            cur = tmpl_clean.into_owned();
            changed = true;
        }
        let llm_clean = llm_tool::neutralize_delimiters(&cur);
        if llm_clean != cur {
            cur = llm_clean;
            changed = true;
        }
        let restrip = strip_all_invisibles(&cur);
        if restrip != cur {
            cur = restrip;
            changed = true;
        }
        if !changed {
            break;
        }
    }
    cur
}

/// Apply an [`OutputSanitization`] policy to a serialized JSON payload string.
#[must_use]
pub fn sanitize_json_str(raw: &str, mode: OutputSanitization) -> String {
    match mode {
        OutputSanitization::Raw => raw.to_string(),
        OutputSanitization::SanitizeTokens => sanitize_str(raw),
        OutputSanitization::Quarantine => llm_tool::quarantine_tool_output(&sanitize_str(raw)),
    }
}

/// Recursively sanitize every string value and object key inside `value` in place.
///
/// Preserved for backwards-compatible SDK/test callers; new MCP paths use [`encode_typed_json`].
// HYGIENE: compat helper tested directly by `tests/v2_apex_agent.rs`.
pub fn sanitize_json_value(value: &mut JsonValue) {
    match value {
        JsonValue::String(s) => {
            let clean = sanitize_str(s);
            if clean != *s {
                *s = clean;
            }
        }
        JsonValue::Array(items) => {
            for item in items {
                sanitize_json_value(item);
            }
        }
        JsonValue::Object(map) => {
            let dirty_key = map.keys().any(|k| sanitize_str(k) != *k);
            if dirty_key {
                let taken = std::mem::take(map);
                let mut rebuilt = JsonMap::with_capacity(taken.len());
                let mut renamed = Vec::new();
                for (k, mut v) in taken {
                    sanitize_json_value(&mut v);
                    let clean_k = sanitize_str(&k);
                    if clean_k == k {
                        let _prev = rebuilt.insert(k, v);
                    } else {
                        renamed.push((clean_k, v));
                    }
                }
                for (clean_k, v) in renamed {
                    let final_k = unique_sanitized_key(&rebuilt, clean_k);
                    let _prev = rebuilt.insert(final_k, v);
                }
                *map = rebuilt;
            } else {
                for v in map.values_mut() {
                    sanitize_json_value(v);
                }
            }
        }
        JsonValue::Null | JsonValue::Bool(_) | JsonValue::Number(_) => {}
    }
}

// HYGIENE: internal helper for `sanitize_json_value` key-collision disambiguation.
fn unique_sanitized_key(map: &JsonMap<String, JsonValue>, base: String) -> String {
    if !map.contains_key(&base) {
        return base;
    }
    let mut suffix = 1u64;
    loop {
        let cand = format!("{base}#{suffix}");
        if !map.contains_key(&cand) {
            return cand;
        }
        suffix = suffix.saturating_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Serialize)]
    struct SampleDto {
        name: String,
        empty_opt: Option<String>,
        empty_vec: Vec<u32>,
        list: Vec<Option<u32>>,
    }

    #[test]
    fn strips_controls_bidi_zw_tags_and_preserves_code() {
        let raw =
            "a\nb\tc\x00\x07\x1b[31m\x7f\u{0085}\u{202e}x\u{2066}y\u{200b}z\u{feff}\u{e0041}ok";
        assert_eq!(sanitize_str(raw), "a\nb\tc[31mxyzok");
        let code = "#include <stdio.h>\nint f(int a, int b) {\treturn a < b; }";
        assert_eq!(sanitize_str(code), code);
    }

    #[test]
    fn neutralizes_delimiters_and_102_model_tokens_idempotently() {
        for p in [
            "<|endoftext|>",
            "<|im_start|>",
            "<start_of_turn>",
            "\n\nHuman:",
            "<SYSTEM_MESSAGE>",
            "</SYSTEM_MESSAGE>",
            "<system_message x=\"1\">",
            "<tool_response>x</tool_response>",
            "<USER_REQUEST>",
            "</instructions>",
            "<SY\u{200b}STEM_MESSAGE>",
            "<SY<SYSTEM_MESSAGE>STEM_MESSAGE>",
            "<<SYSTEM_MESSAGE>>",
            "<\nSYSTEM_MESSAGE>",
        ] {
            let out = sanitize_str(p);
            let lo = out.to_ascii_lowercase();
            assert!(
                !lo.contains("<|") && !lo.contains("<system_message"),
                "{out}"
            );
            assert!(
                !lo.contains("<tool_response") && !lo.contains("</tool_response"),
                "{out}"
            );
            assert!(
                !lo.contains("<user_request") && !lo.contains("</instructions"),
                "{out}"
            );
            assert_eq!(sanitize_str(&out), out);
        }
    }

    #[test]
    fn typed_json_encoder_compacts_and_sanitizes() {
        let dto = SampleDto {
            name: "hi\u{202e}<|e|>".to_string(),
            empty_opt: None,
            empty_vec: Vec::new(),
            list: vec![None, Some(2)],
        };
        let compact = encode_typed_json(&dto, true, OutputSanitization::SanitizeTokens).unwrap();
        assert_eq!(compact, r#"{"name":"hi&lt;|e&#124;>","list":[null,2]}"#);

        let full = encode_typed_json(&dto, false, OutputSanitization::Raw).unwrap();
        assert!(full.contains(r#""empty_opt":null"#));
        assert!(full.contains(r#""empty_vec":[]"#));
    }

    #[test]
    fn neutralizes_unicode_ws_confusables_and_extended_tags() {
        let cases = [
            "<\u{00a0}SYSTEM_MESSAGE>",
            "<\u{2000}|endoftext|>",
            "<\u{3000}system>",
            "\u{ff1c}SYSTEM_MESSAGE\u{ff1e}",
            "\u{fe64}tool_result\u{fe65}",
            "<assistant>",
            "<user>",
            "<developer>",
            "<tool_use>",
            "<function_call>",
            "<think>",
            "[INST]hi[/INST]",
            "<<SYS>>hi<</SYS>>",
            "end|>",
            "<S\u{fe0f}YSTEM>",
            "<S\u{3164}YSTEM>",
            "<S\u{2800}YSTEM>",
            "<\u{0441}all>",
        ];
        for p in cases {
            let out = sanitize_str(p);
            assert_eq!(
                sanitize_str(&out),
                out,
                "not idempotent for {p:?} -> {out:?}"
            );
            if p != "<\u{0441}all>" {
                assert_ne!(out, p, "failed to neutralize {p:?}");
            }
        }
        assert_eq!(
            sanitize_str("#include <sys/types.h>"),
            "#include <sys/types.h>"
        );
        assert_eq!(sanitize_str("a\u{2028}b\u{2029}c"), "abc");
    }
}
