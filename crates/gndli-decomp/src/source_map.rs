//! Bidirectional source-map spans and cursor-tracking writer shared by C11 and Rust printers.

use gndli_core::Address;
use serde::{Deserialize, Serialize};

/// Single source-map entry linking an emitted text range back to a guest [`Address`].
///
/// `line` and `col_start` are 1-based; `col_end` is 1-based exclusive on `line` (clamped to
/// `>= col_start` when a span crosses lines); `byte_start..byte_end` is the exact half-open
/// UTF-8 byte range in the emitted string.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SourceSpan {
    /// 1-based starting line number.
    pub line: u32,
    /// 1-based starting column number (UTF-8 byte offset within line).
    pub col_start: u32,
    /// 1-based exclusive ending column number on the starting line.
    pub col_end: u32,
    /// Half-open starting byte offset into the emitted text.
    pub byte_start: usize,
    /// Half-open exclusive ending byte offset into the emitted text.
    pub byte_end: usize,
    /// Originating guest machine address.
    pub addr: Address,
}

/// Ordered collection of [`SourceSpan`]s emitted alongside C11 or Rust pseudocode.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceMap {
    /// Spans in deterministic monotonic `(byte_start, byte_end)` order.
    pub spans: Vec<SourceSpan>,
}

impl SourceMap {
    /// Verify that all spans lie within `text_len`, satisfy `byte_start <= byte_end`, and
    /// appear in monotonic `byte_start` order.
    #[must_use]
    pub fn is_valid(&self, text_len: usize) -> bool {
        let mut prev_start = 0usize;
        for span in &self.spans {
            if span.byte_start > span.byte_end || span.byte_end > text_len {
                return false;
            }
            if span.byte_start < prev_start {
                return false;
            }
            if span.line == 0 || span.col_start == 0 || span.col_end < span.col_start {
                return false;
            }
            prev_start = span.byte_start;
        }
        true
    }

    /// Sort and deduplicate spans defensively (preserving emission order on ties).
    pub fn normalize(&mut self) {
        self.spans
            .sort_by_key(|s| (s.byte_start, s.byte_end, s.addr));
        self.spans.dedup();
    }
}

/// Shared cursor-tracking text writer used by both `print_c` and `print_rs`.
///
/// Supports AST-printer-driven line wrapping via [`Self::allow_break`] so emitted lines stay
/// within soft/hard column budgets without ever splitting inside string/char literals or comments
/// and without mutating [`SourceMap`] validity.
pub(crate) struct SourceWriter {
    pub(crate) buf: String,
    pub(crate) unaligned: bool,
    pub(crate) ptr_bits: u16,
    pub(crate) allow_subint_promo: bool,
    pub(crate) safe_subint_vars: std::collections::BTreeMap<String, u16>,
    pub(crate) wrap_soft: usize,
    pub(crate) wrap_hard: usize,
    cursor_byte: usize,
    line_start: usize,
    line: u32,
    col: u32,
    paren_depth: u16,
    breaks: Vec<(usize, u16, u8)>,
    spans: Vec<SourceSpan>,
}

#[derive(Clone, Copy)]
pub(crate) struct Mark {
    byte: usize,
    line: u32,
    col: u32,
}

impl SourceWriter {
    pub(crate) fn new() -> Self {
        Self {
            buf: String::with_capacity(512),
            unaligned: false,
            ptr_bits: 64,
            allow_subint_promo: false,
            safe_subint_vars: std::collections::BTreeMap::new(),
            wrap_soft: 0,
            wrap_hard: 0,
            cursor_byte: 0,
            line_start: 0,
            line: 1,
            col: 1,
            paren_depth: 0,
            breaks: Vec::new(),
            spans: Vec::new(),
        }
    }

    /// Enable AST-printer-driven line wrapping at `soft` / `hard` column thresholds.
    pub(crate) fn enable_wrap(&mut self, soft: usize, hard: usize) {
        self.wrap_soft = soft;
        self.wrap_hard = hard;
    }

    /// Record a candidate line-break position right before an emitted operator or after a comma.
    /// Lower `prio` values are preferred (`0`: `&&`/`||`, `1`: `,`, `2`: `|`/`^`, `3`: `+`, `4`:
    /// other binary operators, `5`: chained `.wrapping_*`).
    pub(crate) fn allow_break(&mut self, prio: u8) {
        if self.wrap_hard > 0 {
            self.breaks.push((self.buf.len(), self.paren_depth, prio));
        }
    }

    /// Copy recorded break points from a scratch [`SourceWriter`] slice (`trimmed_left..trimmed_left + inner_len`)
    /// into `self` starting at `dest_base`.
    pub(crate) fn import_breaks_from(
        &mut self,
        other: &Self,
        trimmed_left: usize,
        inner_len: usize,
        dest_base: usize,
    ) {
        if self.wrap_hard == 0 {
            return;
        }
        let end = trimmed_left.saturating_add(inner_len);
        for &(pos, depth, prio) in &other.breaks {
            if pos >= trimmed_left && pos <= end {
                self.breaks
                    .push((dest_base + (pos - trimmed_left), depth, prio));
            }
        }
    }

    pub(crate) fn mark(&self) -> Mark {
        Mark {
            byte: self.buf.len(),
            line: self.line,
            col: self.col,
        }
    }

    pub(crate) fn push_str(&mut self, s: &str) {
        if self.wrap_hard > 0 && s.ends_with('\n') && !s[..s.len() - 1].contains('\n') {
            let prefix = &s[..s.len() - 1];
            self.buf.push_str(prefix);
            self.advance_cursor_to_end();
            self.wrap_pending_line();
            self.buf.push('\n');
            self.advance_cursor_to_end();
            return;
        }
        self.buf.push_str(s);
        self.advance_cursor_to_end();
    }

    pub(crate) fn wrap_pending_line(&mut self) {
        if self.wrap_hard == 0 || self.breaks.is_empty() {
            return;
        }
        let line_len = self.buf.len().saturating_sub(self.line_start);
        if line_len <= self.wrap_soft {
            return;
        }
        let base_indent = self.buf.as_bytes()[self.line_start..]
            .iter()
            .take_while(|&&b| b == b' ')
            .count();
        let cont_indent = base_indent.saturating_add(4).min(64);
        let cont_str: String = core::iter::repeat_n(' ', cont_indent).collect();
        let mut breaks = core::mem::take(&mut self.breaks);
        let mut seg_start = self.line_start;
        let mut delta = 0isize;
        let mut b_idx = 0usize;
        while self.buf.len().saturating_sub(seg_start) > self.wrap_soft && b_idx < breaks.len() {
            let mut best_soft: Option<(usize, (u8, u16, usize), usize)> = None;
            let mut best_hard: Option<(usize, (u8, u16, usize), usize)> = None;
            let mut best_any: Option<(usize, usize)> = None;
            for (k, &(orig_pos, depth, prio)) in breaks.iter().enumerate().skip(b_idx) {
                let pos = (orig_pos as isize + delta) as usize;
                if pos <= seg_start + cont_indent || pos >= self.buf.len() {
                    continue;
                }
                let col = pos - seg_start;
                if best_any.is_none() {
                    best_any = Some((k, pos));
                }
                let key = (prio, depth, usize::MAX - col);
                if col <= self.wrap_soft && best_soft.is_none_or(|(_, bk, _)| key < bk) {
                    best_soft = Some((k, key, pos));
                }
                if col <= self.wrap_hard && best_hard.is_none_or(|(_, bk, _)| key < bk) {
                    best_hard = Some((k, key, pos));
                }
            }
            let chosen = best_soft
                .map(|(k, _, p)| (k, p))
                .or_else(|| best_hard.map(|(k, _, p)| (k, p)))
                .or(best_any);
            let Some((k, mut pos)) = chosen else {
                break;
            };
            // Drop any single space immediately before `pos` to keep lines free of trailing spaces.
            let mut trim_before = 0usize;
            while pos > seg_start && self.buf.as_bytes()[pos - 1] == b' ' {
                pos -= 1;
                trim_before += 1;
            }
            let mut trim_after = 0usize;
            while pos + trim_before + trim_after < self.buf.len()
                && self.buf.as_bytes()[pos + trim_before + trim_after] == b' '
            {
                trim_after += 1;
            }
            let mut replacement = String::with_capacity(1 + cont_indent);
            replacement.push('\n');
            replacement.push_str(&cont_str);
            self.buf
                .replace_range(pos..pos + trim_before + trim_after, &replacement);
            delta += replacement.len() as isize - (trim_before + trim_after) as isize;
            seg_start = pos + 1;
            b_idx = k + 1;
            // Keep `breaks` clean against unreachable jumps.
            if self.buf.len() > 2_000_000 {
                breaks.clear();
                break;
            }
        }
        // Recompute line/col/cursor from `self.line_start` after inserting newlines.
        let added_nls = self.buf.as_bytes()[self.line_start..]
            .iter()
            .filter(|&&b| b == b'\n')
            .count();
        if added_nls > 0 {
            self.line = self.line.saturating_add(added_nls as u32);
            self.line_start = self.buf[..].rfind('\n').map_or(0, |p| p + 1);
            self.col = (self.buf.len() - self.line_start) as u32 + 1;
        }
        self.cursor_byte = self.buf.len();
    }

    pub(crate) fn indent(&mut self, level: usize) {
        for _ in 0..level {
            self.buf.push_str("    ");
        }
        self.col = self.col.saturating_add((level * 4) as u32);
        self.cursor_byte = self.buf.len();
    }

    pub(crate) fn advance_cursor_to_end(&mut self) {
        for (i, &b) in self.buf.as_bytes()[self.cursor_byte..].iter().enumerate() {
            if b == b'\n' {
                self.line = self.line.saturating_add(1);
                self.col = 1;
                self.line_start = self.cursor_byte + i + 1;
                self.breaks.clear();
                self.paren_depth = 0;
            } else {
                self.col = self.col.saturating_add(1);
                if b == b'(' {
                    self.paren_depth = self.paren_depth.saturating_add(1);
                } else if b == b')' {
                    self.paren_depth = self.paren_depth.saturating_sub(1);
                }
            }
        }
        self.cursor_byte = self.buf.len();
    }

    pub(crate) fn record_span(&mut self, start: Mark, addr: Option<Address>) {
        let Some(addr) = addr else {
            return;
        };
        let end_byte = self.buf.len();
        if end_byte < start.byte {
            return;
        }
        let col_end = if self.line == start.line {
            self.col.max(start.col)
        } else {
            // Compute end column on the starting line.
            let slice = &self.buf.as_bytes()[start.byte..end_byte];
            let first_nl = slice
                .iter()
                .position(|&b| b == b'\n')
                .unwrap_or(slice.len());
            start.col.saturating_add(first_nl as u32)
        };
        self.spans.push(SourceSpan {
            line: start.line,
            col_start: start.col,
            col_end,
            byte_start: start.byte,
            byte_end: end_byte,
            addr,
        });
    }

    pub(crate) fn finish(mut self) -> (String, SourceMap) {
        self.spans
            .sort_by_key(|s| (s.byte_start, s.byte_end, s.addr));
        self.spans.dedup();
        (self.buf, SourceMap { spans: self.spans })
    }
}
