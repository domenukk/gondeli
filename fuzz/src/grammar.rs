// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in `LibAFL 0.16` `Nautilus` context-free grammar generator and tree mutators.
//!
//! Wraps [`NautilusContext`], [`NautilusGenerator`], [`NautilusInput`],
//! [`NautilusRandomMutator`], [`NautilusRecursionMutator`], and [`NautilusSpliceMutator`]
//! (all strictly `MIT OR Apache-2.0` — no `nautilus_py` / Python dependency).

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use libafl::HasMetadata;
use libafl::corpus::{CorpusId, InMemoryCorpus};
use libafl::generators::Generator;
use libafl::inputs::{BytesInput, FromTargetBytesConverter};
use libafl::mutators::{HavocScheduledMutator, MutationResult, Mutator};
use libafl::state::{HasRand, StdState};
use libafl_bolts::Named;
use libafl_bolts::rands::{Rand, StdRand};
use libafl_bolts::tuples::tuple_list;

pub use libafl::feedbacks::NautilusChunksMetadata;
pub use libafl::generators::nautilus::{NautilusContext, NautilusGenerator};
pub use libafl::inputs::nautilus::{NautilusBytesConverter, NautilusInput};
pub use libafl::mutators::nautilus::{
    NautilusRandomMutator, NautilusRecursionMutator, NautilusSpliceMutator,
};

use crate::config::{FuzzError, read_regular_file_bounded};

/// Default maximum parse-tree depth passed to [`NautilusContext::with_rules`].
pub const DEFAULT_GRAMMAR_DEPTH: usize = 16;
/// Hard upper bound on parse-tree depth to prevent unbounded expansion.
pub const MAX_GRAMMAR_DEPTH: usize = 64;
/// Hard upper bound on a JSON grammar file (`4 MiB`).
pub const MAX_GRAMMAR_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Hard upper bound on the number of grammar production rules.
pub const MAX_GRAMMAR_RULES: usize = 65_536;
/// Hard upper bound on generated grammar seed inputs per call.
pub const MAX_GRAMMAR_SEEDS: usize = 65_536;
/// Hard upper bound on the shortest derivation size of any single nonterminal.
const MAX_MIN_DERIVATION_LEN: usize = 1_000_000;
/// Maximum raw input byte length attempted during live reverse-parsing into a tree.
const MAX_LIVE_PARSE_BYTES: usize = 4_096;
/// Maximum derivation trees persisted inside a live [`NautilusChunksMetadata`] scratch directory.
const MAX_LIVE_NAUTILUS_TREES: usize = 512;

static WORKDIR_COUNTER: AtomicU64 = AtomicU64::new(0);

type NautilusState =
    StdState<InMemoryCorpus<NautilusInput>, NautilusInput, StdRand, InMemoryCorpus<NautilusInput>>;

pub(crate) struct ScopedChunkDir {
    path: PathBuf,
}

impl ScopedChunkDir {
    pub(crate) fn create() -> Result<Self, FuzzError> {
        let seq = WORKDIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = std::env::temp_dir().join(format!(
            "gndli-nautilus-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScopedChunkDir {
    fn drop(&mut self) {
        let _removed = fs::remove_dir_all(&self.path);
    }
}

/// Validated `Nautilus` context-free grammar backed by `LibAFL 0.16`.
#[derive(Debug)]
pub struct NautilusGrammar {
    ctx: NautilusContext,
    depth: usize,
    rule_count: usize,
}

impl NautilusGrammar {
    /// Compile a validated slice of `(nonterminal, rhs)` production rules.
    ///
    /// The first rule's nonterminal is bound as the grammar start symbol (`START`).
    pub fn from_rules(tree_depth: usize, rules: &[(String, String)]) -> Result<Self, FuzzError> {
        if tree_depth == 0 || tree_depth > MAX_GRAMMAR_DEPTH {
            return Err(FuzzError::Config(format!(
                "grammar_depth must be in 1..={MAX_GRAMMAR_DEPTH} (got {tree_depth})"
            )));
        }
        if rules.is_empty() {
            return Err(FuzzError::Config(
                "grammar must contain at least one production rule".to_string(),
            ));
        }
        if rules.len() > MAX_GRAMMAR_RULES {
            return Err(FuzzError::Config(format!(
                "grammar rule count {} exceeds cap {MAX_GRAMMAR_RULES}",
                rules.len()
            )));
        }
        let mut defined: BTreeSet<&str> = BTreeSet::new();
        for (idx, (lhs, _rhs)) in rules.iter().enumerate() {
            if !is_valid_nt_name(lhs) {
                return Err(FuzzError::Config(format!(
                    "grammar rule {idx} has invalid nonterminal `{lhs}` \
                     (must match ^[A-Z][a-zA-Z0-9_-]*$)"
                )));
            }
            if lhs == "START" {
                return Err(FuzzError::Config(format!(
                    "grammar rule {idx} must not redefine reserved nonterminal `START`"
                )));
            }
            let _ins = defined.insert(lhs.as_str());
        }
        let mut parsed_refs: Vec<(&str, Vec<&str>)> = Vec::with_capacity(rules.len());
        for (idx, (lhs, rhs)) in rules.iter().enumerate() {
            let refs = extract_nonterminal_refs(rhs)?;
            for &sym in &refs {
                if !defined.contains(sym) {
                    return Err(FuzzError::Config(format!(
                        "grammar rule {idx} references undefined nonterminal `{{{sym}}}`"
                    )));
                }
            }
            parsed_refs.push((lhs.as_str(), refs));
        }
        // Monotonic fixed-point productivity and bounded min-derivation-size check
        // (prevents `libafl`'s `Context::calc_min_len` from panicking on unproductive
        // rules or exponential derivation-length overflow).
        let mut min_len: BTreeMap<&str, usize> = BTreeMap::new();
        loop {
            let mut changed = false;
            for (lhs, refs) in &parsed_refs {
                let mut total: usize = 1;
                let mut all_known = true;
                for &sym in refs {
                    let Some(&sub) = min_len.get(sym) else {
                        all_known = false;
                        break;
                    };
                    total = total.checked_add(sub).ok_or_else(|| {
                        FuzzError::Config(format!(
                            "grammar nonterminal `{lhs}` minimum derivation length overflows"
                        ))
                    })?;
                    if total > MAX_MIN_DERIVATION_LEN {
                        return Err(FuzzError::Config(format!(
                            "grammar nonterminal `{lhs}` minimum derivation length exceeds \
                             {MAX_MIN_DERIVATION_LEN}"
                        )));
                    }
                }
                if all_known {
                    match min_len.get_mut(lhs) {
                        Some(cur) if total < *cur => {
                            *cur = total;
                            changed = true;
                        }
                        Some(_) => {}
                        None => {
                            let _prev = min_len.insert(lhs, total);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if min_len.len() != defined.len() {
            let first = defined
                .iter()
                .copied()
                .find(|nt| !min_len.contains_key(nt))
                .unwrap_or("?");
            return Err(FuzzError::Config(format!(
                "grammar nonterminal `{first}` is unproductive (no terminating derivation)"
            )));
        }
        let borrowed: Vec<(&str, &[u8])> = rules
            .iter()
            .map(|(lhs, rhs)| (lhs.as_str(), rhs.as_bytes()))
            .collect();
        let ctx = NautilusContext::with_rules(tree_depth, &borrowed)
            .ok_or_else(|| FuzzError::Config("failed to initialize NautilusContext".to_string()))?;
        Ok(Self {
            ctx,
            depth: tree_depth,
            rule_count: rules.len(),
        })
    }

    /// Parse a JSON grammar (`[["NONTERM", "expansion"], ...]`).
    pub fn from_json_str(tree_depth: usize, raw: &str) -> Result<Self, FuzzError> {
        let rows: Vec<Vec<String>> = serde_json::from_str(raw)
            .map_err(|err| FuzzError::Config(format!("invalid JSON grammar: {err}")))?;
        let mut rules = Vec::with_capacity(rows.len());
        for (idx, row) in rows.into_iter().enumerate() {
            let mut it = row.into_iter();
            let (Some(lhs), Some(rhs), None) = (it.next(), it.next(), it.next()) else {
                return Err(FuzzError::Config(format!(
                    "grammar entry {idx} must be a 2-element [nonterminal, rhs] array"
                )));
            };
            rules.push((lhs, rhs));
        }
        Self::from_rules(tree_depth, &rules)
    }

    /// Load a bounded, non-symlink JSON grammar file from disk.
    pub fn from_json_file(tree_depth: usize, path: &Path) -> Result<Self, FuzzError> {
        let bytes = read_regular_file_bounded(path, MAX_GRAMMAR_FILE_BYTES, "grammar file")?;
        let text = std::str::from_utf8(&bytes).map_err(|err| {
            FuzzError::Config(format!(
                "grammar file `{}` is not UTF-8: {err}",
                path.display()
            ))
        })?;
        Self::from_json_str(tree_depth, text)
    }

    /// Borrow the underlying [`NautilusContext`].
    #[must_use]
    pub const fn context(&self) -> &NautilusContext {
        &self.ctx
    }

    /// Return the configured parse-tree depth.
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Return the number of compiled production rules (excluding the synthetic `START` rule).
    #[must_use]
    pub const fn rule_count(&self) -> usize {
        self.rule_count
    }

    /// Serialize a [`NautilusInput`] derivation tree into raw target bytes.
    #[must_use]
    pub fn unparse(&self, input: &NautilusInput) -> Vec<u8> {
        let mut out = Vec::new();
        input.unparse(&self.ctx, &mut out);
        out
    }

    /// Parse raw bytes back into a [`NautilusInput`] derivation tree using [`NautilusBytesConverter`].
    pub fn parse_bytes(&self, bytes: &[u8]) -> Result<NautilusInput, FuzzError> {
        let mut conv = NautilusBytesConverter::new(&self.ctx);
        let mut unit = ();
        Ok(conv.convert_from_target_bytes(&mut unit, bytes)?)
    }

    /// Generate `count` derivation trees using [`NautilusGenerator`].
    pub fn generate_inputs(
        &self,
        count: usize,
        seed: u64,
    ) -> Result<Vec<NautilusInput>, FuzzError> {
        if count > MAX_GRAMMAR_SEEDS {
            return Err(FuzzError::Config(format!(
                "grammar seed count {count} exceeds cap {MAX_GRAMMAR_SEEDS}"
            )));
        }
        let mut state = build_state(seed, None)?;
        let mut generator = NautilusGenerator::new(&self.ctx);
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(generator.generate(&mut state)?);
        }
        Ok(out)
    }

    /// Generate `seed_count` initial grammar inputs and apply `mutations_per_seed` rounds of
    /// [`NautilusRandomMutator`], [`NautilusRecursionMutator`], and [`NautilusSpliceMutator`]
    /// (backed by a temporary [`NautilusChunksMetadata`] directory cleaned up on return).
    ///
    /// Returns deduplicated byte slices truncated/bounded to `<= max_len`.
    pub fn generate_and_mutate_bytes(
        &self,
        seed_count: usize,
        mutations_per_seed: usize,
        seed: u64,
        max_len: usize,
    ) -> Result<Vec<Vec<u8>>, FuzzError> {
        if seed_count == 0 || max_len == 0 {
            return Ok(Vec::new());
        }
        if seed_count > MAX_GRAMMAR_SEEDS {
            return Err(FuzzError::Config(format!(
                "grammar_seeds {seed_count} exceeds cap {MAX_GRAMMAR_SEEDS}"
            )));
        }
        let chunk_dir = ScopedChunkDir::create()?;
        let mut state = build_state(seed, Some(&chunk_dir.path))?;
        let mut generator = NautilusGenerator::new(&self.ctx);
        let mut random_mut = NautilusRandomMutator::new(&self.ctx);
        let mut rec_mut = NautilusRecursionMutator::new(&self.ctx);
        let mut splice_mut = NautilusSpliceMutator::new(&self.ctx);
        let mut havoc = HavocScheduledMutator::new(tuple_list!(
            NautilusRandomMutator::new(&self.ctx),
            NautilusRecursionMutator::new(&self.ctx),
            NautilusSpliceMutator::new(&self.ctx),
        ));

        let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut record = |raw: Vec<u8>| {
            if !raw.is_empty() && raw.len() <= max_len && seen.insert(raw.clone()) {
                out.push(raw);
            }
        };

        let mut trees = Vec::with_capacity(seed_count);
        for _ in 0..seed_count {
            let input = generator.generate(&mut state)?;
            record(self.unparse(&input));
            if let Ok(meta) = state.metadata_mut::<NautilusChunksMetadata>() {
                meta.cks.add_tree(input.tree.clone(), &self.ctx.ctx);
            }
            trees.push(input);
        }

        for tree in &trees {
            for round in 0..mutations_per_seed {
                let mut cand = tree.clone();
                let _res = match round % 4 {
                    0 => random_mut.mutate(&mut state, &mut cand)?,
                    1 => rec_mut.mutate(&mut state, &mut cand)?,
                    2 => splice_mut.mutate(&mut state, &mut cand)?,
                    _ => havoc.mutate(&mut state, &mut cand)?,
                };
                record(self.unparse(&cand));
            }
        }
        Ok(out)
    }

    pub(crate) fn attach_chunks_metadata<S: HasMetadata>(
        &self,
        state: &mut S,
        dir: &Path,
        initial_trees: &[NautilusInput],
    ) -> Result<(), FuzzError> {
        let dir_str = dir.to_str().ok_or_else(|| {
            FuzzError::Config("Nautilus chunk directory path must be valid UTF-8".to_string())
        })?;
        let mut meta = NautilusChunksMetadata::new(dir_str.to_string());
        for tree in initial_trees {
            if meta.cks.trees() >= MAX_LIVE_NAUTILUS_TREES {
                break;
            }
            if !tree.tree.rules.is_empty() {
                meta.cks.add_tree(tree.tree.clone(), &self.ctx.ctx);
            }
        }
        state.add_metadata(meta);
        Ok(())
    }
}

/// Live `LibAFL` [`Mutator`] bridging [`NautilusGrammar`] tree mutations to [`BytesInput`].
///
/// Attempts to reverse-parse the current input (up to `4 KiB`) into a derivation tree; when
/// bytes no longer conform to the grammar (e.g. after havoc), generates a fresh derivation
/// tree from [`NautilusGenerator`]. Applies [`NautilusRandomMutator`],
/// [`NautilusRecursionMutator`], [`NautilusSpliceMutator`] (when [`NautilusChunksMetadata`]
/// is populated in `state`), and fresh generation, then unparses back to bounded bytes.
#[derive(Debug)]
pub struct NautilusBytesMutator<'a> {
    grammar: &'a NautilusGrammar,
    generator: NautilusGenerator<'a>,
    random: NautilusRandomMutator<'a>,
    recursion: NautilusRecursionMutator<'a>,
    splice: NautilusSpliceMutator<'a>,
    max_len: usize,
    scratch: Vec<u8>,
}

impl<'a> NautilusBytesMutator<'a> {
    /// Create a live [`NautilusBytesMutator`] capped at `max_len` emitted bytes.
    #[must_use]
    pub fn new(grammar: &'a NautilusGrammar, max_len: usize) -> Self {
        let ctx = grammar.context();
        Self {
            grammar,
            generator: NautilusGenerator::new(ctx),
            random: NautilusRandomMutator::new(ctx),
            recursion: NautilusRecursionMutator::new(ctx),
            splice: NautilusSpliceMutator::new(ctx),
            max_len: max_len.max(1),
            scratch: Vec::new(),
        }
    }

    fn maybe_record_chunk<S: HasMetadata>(&self, state: &mut S, tree: &NautilusInput) {
        if tree.tree.rules.is_empty() {
            return;
        }
        if let Ok(meta) = state.metadata_mut::<NautilusChunksMetadata>()
            && meta.cks.trees() < MAX_LIVE_NAUTILUS_TREES
        {
            meta.cks
                .add_tree(tree.tree.clone(), &self.grammar.context().ctx);
        }
    }
}

impl Named for NautilusBytesMutator<'_> {
    fn name(&self) -> &Cow<'static, str> {
        static NAME: Cow<'static, str> = Cow::Borrowed("NautilusBytesMutator");
        &NAME
    }
}

impl<S: HasRand + HasMetadata> Mutator<BytesInput, S> for NautilusBytesMutator<'_> {
    fn mutate(
        &mut self,
        state: &mut S,
        input: &mut BytesInput,
    ) -> Result<MutationResult, libafl::Error> {
        let raw = input.as_ref();
        let parse_cap = self.max_len.min(MAX_LIVE_PARSE_BYTES);
        let parsed = if !raw.is_empty() && raw.len() <= parse_cap {
            match self.grammar.parse_bytes(raw) {
                Ok(tree) if !tree.tree.rules.is_empty() => Some(tree),
                Ok(_) => None,
                Err(_parse_err) => None,
            }
        } else {
            None
        };

        let (mut tree, was_parsed) = match parsed {
            Some(tree) => {
                self.maybe_record_chunk(state, &tree);
                (tree, true)
            }
            None => (self.generator.generate(state)?, false),
        };
        if tree.tree.rules.is_empty() {
            return Ok(MutationResult::Skipped);
        }

        let choice = state.rand_mut().next() % 4;
        if was_parsed {
            let has_chunks = state
                .metadata_map()
                .get::<NautilusChunksMetadata>()
                .is_some_and(|meta| meta.cks.trees() > 0);
            let _res = match choice {
                0 => self.random.mutate(state, &mut tree)?,
                1 => self.recursion.mutate(state, &mut tree)?,
                2 if has_chunks => self.splice.mutate(state, &mut tree)?,
                2 => self.random.mutate(state, &mut tree)?,
                _ => {
                    tree = self.generator.generate(state)?;
                    MutationResult::Mutated
                }
            };
        } else if choice == 0 {
            let _res = self.random.mutate(state, &mut tree)?;
        }

        if tree.tree.rules.is_empty() {
            return Ok(MutationResult::Skipped);
        }
        tree.unparse(self.grammar.context(), &mut self.scratch);
        if self.scratch.is_empty()
            || self.scratch.len() > self.max_len
            || self.scratch.as_slice() == raw
        {
            return Ok(MutationResult::Skipped);
        }
        *input = BytesInput::new(self.scratch.clone());
        Ok(MutationResult::Mutated)
    }

    fn post_exec(
        &mut self,
        _state: &mut S,
        _new_corpus_id: Option<CorpusId>,
    ) -> Result<(), libafl::Error> {
        Ok(())
    }
}

fn build_state(seed: u64, chunk_dir: Option<&Path>) -> Result<NautilusState, FuzzError> {
    let mut state = StdState::new(
        StdRand::with_seed(seed),
        InMemoryCorpus::new(),
        InMemoryCorpus::new(),
        &mut (),
        &mut (),
    )?;
    if let Some(dir) = chunk_dir {
        let dir_str = dir.to_str().ok_or_else(|| {
            FuzzError::Config("Nautilus chunk directory path must be valid UTF-8".to_string())
        })?;
        state.add_metadata(NautilusChunksMetadata::new(dir_str.to_string()));
    }
    Ok(state)
}

fn is_valid_nt_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn is_valid_nt_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    matches!(bytes.first(), Some(b'A'..=b'Z')) && bytes[1..].iter().all(|&b| is_valid_nt_char(b))
}

fn parse_nt_description(inner: &str) -> Option<&str> {
    match inner.split_once(':') {
        Some((base, tag)) => {
            (is_valid_nt_name(base) && tag.bytes().all(is_valid_nt_char) && !tag.contains(':'))
                .then_some(base)
        }
        None => is_valid_nt_name(inner).then_some(inner),
    }
}

fn extract_nonterminal_refs(rhs: &str) -> Result<Vec<&str>, FuzzError> {
    // Mirror `libafl`'s `Rule::tokenize` (`(\{[^}\\]+\})|((?:[^{\\]|\\\{|\\\}|\\)+)`):
    // `\{` and `\}` escape literal braces; any other unescaped `{...}` must satisfy
    // `RuleChild::split_nt_description` (`^[A-Z][a-zA-Z_-0-9]*(?::[a-zA-Z_-0-9]*)?$`).
    let bytes = rhs.as_bytes();
    let mut refs = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if matches!(bytes.get(i + 1), Some(b'{' | b'}')) {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'{' {
            let start = i + 1;
            let Some(rel_end) = rhs[start..].find('}') else {
                return Err(FuzzError::Config(format!(
                    "unterminated `{{` in grammar rhs `{rhs}`"
                )));
            };
            let inner = &rhs[start..start + rel_end];
            let Some(base) = parse_nt_description(inner) else {
                return Err(FuzzError::Config(format!(
                    "invalid nonterminal reference `{{{inner}}}` in grammar rhs `{rhs}` \
                     (must match {{[A-Z][a-zA-Z0-9_-]*[:tag]}})"
                )));
            };
            refs.push(base);
            i = start + rel_end + 1;
        } else {
            i += 1;
        }
    }
    Ok(refs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nautilus_grammar_generates_mutates_and_roundtrips() {
        let json = r#"[
            ["EXPR", "{TERM}"],
            ["EXPR", "({EXPR}+{TERM})"],
            ["TERM", "x"],
            ["TERM", "y"],
            ["TERM", "1"]
        ]"#;
        let grammar = NautilusGrammar::from_json_str(8, json).expect("compile grammar");
        assert_eq!(grammar.depth(), 8);
        assert_eq!(grammar.rule_count(), 5);

        let parsed = grammar.parse_bytes(b"(x+1)").expect("parse valid expr");
        assert_eq!(grammar.unparse(&parsed), b"(x+1)");
        assert!(grammar.parse_bytes(b"(x+z)").is_err());

        let samples = grammar
            .generate_and_mutate_bytes(12, 4, 0x1234_5678, 256)
            .expect("generate and mutate");
        assert!(!samples.is_empty());
        for s in &samples {
            assert!(s.len() <= 256);
            assert!(
                s.iter()
                    .all(|b| matches!(b, b'(' | b')' | b'+' | b'x' | b'y' | b'1')),
                "unexpected bytes: {:?}",
                String::from_utf8_lossy(s)
            );
            assert!(
                grammar.parse_bytes(s).is_ok(),
                "generated invalid sample: {:?}",
                String::from_utf8_lossy(s)
            );
        }
    }

    #[test]
    fn nautilus_grammar_rejects_invalid_specs_and_symlinks() {
        assert!(NautilusGrammar::from_json_str(8, "[]").is_err());
        assert!(NautilusGrammar::from_json_str(0, r#"[["A","a"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{MISSING}"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{A}"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{A}"],["B","b"]]"#).is_err());
        assert!(
            NautilusGrammar::from_json_str(8, r#"[["A","{B}"],["B","{A}"],["C","c"]]"#).is_err()
        );
        assert!(NautilusGrammar::from_json_str(8, r#"[["expr","{term}"],["term","x"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{a{b}"],["B","b"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{}"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A","{A:x:y}"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["START","x"]]"#).is_err());
        assert!(NautilusGrammar::from_json_str(8, r#"[["A"]]"#).is_err());
        // Valid tagged reference and escaped literal braces compile cleanly.
        let tagged = NautilusGrammar::from_json_str(8, r#"[["A","\\{{B:tag}\\}"],["B","ok"]]"#)
            .expect("tagged and escaped");
        assert_eq!(tagged.rule_count(), 2);
        // Oversized seed cap rejected without pre-allocating.
        assert!(tagged.generate_inputs(MAX_GRAMMAR_SEEDS + 1, 1).is_err());

        let dir = std::env::temp_dir().join(format!("gndli-gram-test-{}", std::process::id()));
        let _rm = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let real = dir.join("g.json");
        fs::write(&real, r#"[["S","hi"]]"#).expect("write");
        let g = NautilusGrammar::from_json_file(4, &real).expect("load real");
        assert_eq!(g.rule_count(), 1);
        #[cfg(unix)]
        {
            let link = dir.join("link.json");
            std::os::unix::fs::symlink(&real, &link).expect("symlink");
            assert!(NautilusGrammar::from_json_file(4, &link).is_err());
        }
        let _rm2 = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nautilus_bytes_mutator_handles_valid_invalid_and_single_rule_grammars() {
        let json = r#"[
            ["EXPR", "{TERM}"],
            ["EXPR", "({EXPR}+{TERM})"],
            ["TERM", "x"],
            ["TERM", "y"]
        ]"#;
        let grammar = NautilusGrammar::from_json_str(6, json).expect("compile");
        let dir = ScopedChunkDir::create().expect("chunk dir");
        let seeds = grammar.generate_inputs(4, 7).expect("seeds");
        let mut state: StdState<
            InMemoryCorpus<BytesInput>,
            BytesInput,
            StdRand,
            InMemoryCorpus<BytesInput>,
        > = StdState::new(
            StdRand::with_seed(99),
            InMemoryCorpus::new(),
            InMemoryCorpus::new(),
            &mut (),
            &mut (),
        )
        .expect("state");
        grammar
            .attach_chunks_metadata(&mut state, dir.path(), &seeds)
            .expect("chunks");
        let mut mutator = NautilusBytesMutator::new(&grammar, 64);

        // Non-grammar bytes recover into a valid derivation.
        let mut non_gram = BytesInput::new(b"not-valid!!!".to_vec());
        let res = mutator.mutate(&mut state, &mut non_gram).expect("mutate");
        assert_eq!(res, MutationResult::Mutated);
        assert!(grammar.parse_bytes(non_gram.as_ref()).is_ok());

        // Repeated mutations on valid bytes stay within grammar and max_len.
        let mut mutated_any = false;
        let mut cur = BytesInput::new(b"x".to_vec());
        for _ in 0..32 {
            let mut cand = cur.clone();
            if mutator.mutate(&mut state, &mut cand).expect("step") == MutationResult::Mutated {
                assert!(cand.as_ref().len() <= 64);
                assert!(grammar.parse_bytes(cand.as_ref()).is_ok());
                cur = cand;
                mutated_any = true;
            }
        }
        assert!(mutated_any, "expected at least one grammar mutation");

        // Single-rule non-recursive grammar never panics and skips identical output.
        let single = NautilusGrammar::from_json_str(2, r#"[["S","only"]]"#).expect("single");
        let single_dir = ScopedChunkDir::create().expect("single chunk dir");
        let mut single_state: StdState<
            InMemoryCorpus<BytesInput>,
            BytesInput,
            StdRand,
            InMemoryCorpus<BytesInput>,
        > = StdState::new(
            StdRand::with_seed(11),
            InMemoryCorpus::new(),
            InMemoryCorpus::new(),
            &mut (),
            &mut (),
        )
        .expect("single state");
        let single_seeds = single.generate_inputs(1, 3).expect("single seed");
        single
            .attach_chunks_metadata(&mut single_state, single_dir.path(), &single_seeds)
            .expect("single chunks");
        let mut single_mut = NautilusBytesMutator::new(&single, 16);
        let mut fixed = BytesInput::new(b"only".to_vec());
        assert_eq!(
            single_mut
                .mutate(&mut single_state, &mut fixed)
                .expect("fixed"),
            MutationResult::Skipped
        );
    }
}
