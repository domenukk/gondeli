//! Host-only `z3` CLI SMT-LIB2 solver bridge (`#[cfg(not(target_arch = "wasm32"))]`).
//!
//! Spawns `z3 -smt2 -in -T:<secs>` directly (never through a shell), enforces strict
//! wall-clock timeout with guaranteed `kill()` + `wait()` cleanup on timeout or `Drop`,
//! and verifies every returned `Sat` model against [`SymArena::verify_model`].

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use gndli_core::{FastMap, new_fast_map};
use gndli_ir::mask_u128;

use crate::smt::{ArrayModel, SolverResult, SymArena, SymExprId, SymSolver};
use crate::smt_z3_fmt::{SmtArrayMap, encode_smtlib2_with_arrays};

/// RAII guard ensuring a spawned `z3` child process is killed and reaped on every exit path.
struct ChildGuard(Option<Child>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            let _kill = child.kill();
            let _wait = child.wait();
        }
    }
}

/// SMT-LIB2 `QF_BV` solver backed by an external `z3` binary.
#[derive(Clone, Debug)]
pub struct Z3CliSolver {
    z3_path: PathBuf,
}

impl Default for Z3CliSolver {
    fn default() -> Self {
        Self::from_path()
    }
}

impl Z3CliSolver {
    /// Construct a solver invoking `z3_path` directly (no shell).
    #[must_use]
    pub fn new(z3_path: impl Into<PathBuf>) -> Self {
        Self {
            z3_path: z3_path.into(),
        }
    }

    /// Construct a solver resolving `"z3"` from `PATH`.
    #[must_use]
    pub fn from_path() -> Self {
        Self::new("z3")
    }

    /// Borrow the configured `z3` executable path.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.z3_path
    }
}

/// SMT-LIB2 `QF_BV` / `QF_ABV` solver backed by an external `bitwuzla` binary (`MIT`-licensed).
///
/// Reuses the same strictly escaped SMT-LIB2 encoder, `ChildGuard` process cleanup, wall-clock
/// timeout, and concrete model verifier as [`Z3CliSolver`].
#[derive(Clone, Debug)]
pub struct BitwuzlaCliSolver {
    bin_path: PathBuf,
}

impl Default for BitwuzlaCliSolver {
    fn default() -> Self {
        Self::from_path()
    }
}

impl BitwuzlaCliSolver {
    /// Construct a solver invoking `bin_path` directly (no shell).
    #[must_use]
    pub fn new(bin_path: impl Into<PathBuf>) -> Self {
        Self {
            bin_path: bin_path.into(),
        }
    }

    /// Construct a solver resolving `"bitwuzla"` from `PATH`.
    #[must_use]
    pub fn from_path() -> Self {
        Self::new("bitwuzla")
    }

    /// Borrow the configured `bitwuzla` executable path.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.bin_path
    }
}

impl SymSolver for BitwuzlaCliSolver {
    fn check_sat(
        &self,
        arena: &SymArena,
        constraints: &[SymExprId],
        timeout_ms: u64,
    ) -> SolverResult {
        let clamped_ms = timeout_ms.max(10);
        let limit_arg = format!("--time-limit={clamped_ms}");
        run_smtlib2_cli(
            "bitwuzla",
            &self.bin_path,
            &["--lang=smt2", "--produce-models", &limit_arg],
            arena,
            constraints,
            clamped_ms,
        )
    }
}

impl SymSolver for Z3CliSolver {
    fn check_sat(
        &self,
        arena: &SymArena,
        constraints: &[SymExprId],
        timeout_ms: u64,
    ) -> SolverResult {
        let clamped_ms = timeout_ms.max(10);
        let secs = clamped_ms.div_ceil(1_000).max(1);
        let timeout_arg = format!("-T:{secs}");
        run_smtlib2_cli(
            "z3",
            &self.z3_path,
            &["-smt2", "-in", &timeout_arg],
            arena,
            constraints,
            clamped_ms,
        )
    }
}

fn run_smtlib2_cli(
    label: &str,
    exe_path: &std::path::Path,
    args: &[&str],
    arena: &SymArena,
    constraints: &[SymExprId],
    timeout_ms: u64,
) -> SolverResult {
    if constraints.is_empty() {
        return SolverResult::Sat(BTreeMap::new());
    }
    let (script, vars, array_vars) = match encode_smtlib2_with_arrays(arena, constraints) {
        Ok(triple) => triple,
        Err(err) => return SolverResult::Unknown(err.to_string()),
    };

    let child = match Command::new(exe_path)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return SolverResult::Unknown(format!(
                "{label} binary not found at `{}`",
                exe_path.display()
            ));
        }
        Err(err) => {
            return SolverResult::Unknown(format!("failed to spawn {label}: {err}"));
        }
    };

    let mut guard = ChildGuard(Some(child));
    let Some(ref mut proc_ref) = guard.0 else {
        return SolverResult::Unknown("missing child process handle".to_string());
    };
    let stdin_handle = proc_ref.stdin.take();
    let stdout_handle = proc_ref.stdout.take();
    let stderr_handle = proc_ref.stderr.take();

    let writer_thread = thread::spawn(move || -> std::io::Result<()> {
        if let Some(mut stdin) = stdin_handle {
            stdin.write_all(script.as_bytes())?;
            stdin.flush()?;
        }
        Ok(())
    });
    let stdout_thread = thread::spawn(move || -> String {
        let mut buf = Vec::new();
        if let Some(mut out) = stdout_handle {
            let mut limited = out.by_ref().take(4 * 1024 * 1024);
            let _read = limited.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });
    let stderr_thread = thread::spawn(move || -> String {
        let mut buf = Vec::new();
        if let Some(mut err_s) = stderr_handle {
            let mut limited = err_s.by_ref().take(64 * 1024);
            let _read = limited.read_to_end(&mut buf);
        }
        String::from_utf8_lossy(&buf).into_owned()
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut timed_out = false;
    while let Some(c) = guard.0.as_mut() {
        let status = c.try_wait();
        match status {
            Ok(Some(_exit)) => {
                // Process already exited and was reaped by `try_wait`.
                let _taken = guard.0.take();
                break;
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(err) => {
                drop(guard);
                let _w = writer_thread.join();
                let _o = stdout_thread.join();
                let _e = stderr_thread.join();
                return SolverResult::Unknown(format!("wait failed: {err}"));
            }
        }
    }
    // Explicitly drop guard to kill + reap if still running before joining I/O threads.
    drop(guard);
    let _write_res = writer_thread.join();
    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();

    if timed_out {
        return SolverResult::Unknown(format!("{label} timed out after {timeout_ms} ms"));
    }

    let first_line = stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    match first_line {
        "unsat" => SolverResult::Unsat,
        "unknown" | "timeout" => SolverResult::Unknown(format!("{label} returned `{first_line}`")),
        "sat" => {
            let tokens = lex_sexp(&stdout);
            let mut model = parse_z3_model(&tokens, &vars);
            for name in vars.keys() {
                model.entry(name.clone()).or_insert(0);
            }
            if array_vars.is_empty() {
                if arena.verify_model(constraints, &model) {
                    SolverResult::Sat(model)
                } else {
                    SolverResult::Unknown(format!("{label} model failed concrete verification"))
                }
            } else {
                let mut arr_models = parse_z3_array_models(&tokens, &array_vars);
                for name in array_vars.keys() {
                    arr_models.entry(name.clone()).or_default();
                }
                if arena.verify_model_with_arrays(constraints, &model, &arr_models) {
                    for (aname, am) in &arr_models {
                        for (&idx, &byte) in &am.entries {
                            model.insert(format!("{aname}[{idx:#x}]"), u128::from(byte));
                        }
                        model
                            .entry(format!("{aname}[default]"))
                            .or_insert(u128::from(am.default));
                    }
                    SolverResult::Sat(model)
                } else {
                    SolverResult::Unknown(format!(
                        "{label} QF_ABV model failed concrete verification"
                    ))
                }
            }
        }
        other => SolverResult::Unknown(format!(
            "unexpected {label} output `{other}` (stderr: {})",
            stderr.trim()
        )),
    }
}

/// Minimal S-expression lexer for `z3` `(get-model)` output (handles `|quoted symbols|`).
fn lex_sexp(input: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == ';' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '(' || c == ')' {
            tokens.push(c.to_string());
            i += 1;
            continue;
        }
        if c == '|' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != '|' {
                i += 1;
            }
            if i < chars.len() {
                i += 1;
            }
            tokens.push(chars[start..i].iter().collect());
            continue;
        }
        let start = i;
        while i < chars.len() && !chars[i].is_whitespace() && chars[i] != '(' && chars[i] != ')' {
            i += 1;
        }
        tokens.push(chars[start..i].iter().collect());
    }
    tokens
}

fn parse_z3_model(
    tokens: &[String],
    vars: &BTreeMap<String, (String, u16)>,
) -> BTreeMap<String, u128> {
    let mut rev: FastMap<&str, (&str, u16)> = new_fast_map();
    for (orig, (escaped, bits)) in vars {
        rev.insert(escaped.as_str(), (orig.as_str(), *bits));
        // Z3 omits `|...|` around simple identifiers even when declared quoted.
        rev.insert(orig.as_str(), (orig.as_str(), *bits));
    }

    let mut model = BTreeMap::new();
    let mut i = 0usize;
    while i + 2 < tokens.len() {
        if tokens[i] == "(" && tokens[i + 1] == "define-fun" {
            let sym = tokens[i + 2].as_str();
            if let Some(&(orig_name, bits)) = rev.get(sym) {
                // Skip `define-fun <sym> ( ) (_ BitVec N)` to read the value token(s).
                let mut j = i + 3;
                // Skip parameter list `(...)`.
                j = skip_sexp(tokens, j);
                // Skip sort `(_ BitVec N)`.
                j = skip_sexp(tokens, j);
                if let Some(val) = parse_bv_sexp(tokens, j) {
                    model.insert(orig_name.to_string(), mask_u128(val, bits));
                }
            }
        }
        i += 1;
    }
    model
}

fn parse_z3_array_models(
    tokens: &[String],
    array_vars: &SmtArrayMap,
) -> BTreeMap<String, ArrayModel> {
    let mut rev: FastMap<&str, &str> = new_fast_map();
    for (orig, (escaped, _, _)) in array_vars {
        rev.insert(escaped.as_str(), orig.as_str());
        rev.insert(orig.as_str(), orig.as_str());
    }
    // Collect helper `define-fun` unary functions (e.g. `k!0`) for `(_ as-array k!0)`.
    let mut helpers: FastMap<&str, usize> = new_fast_map();
    let mut i = 0usize;
    while i + 3 < tokens.len() {
        if tokens[i] == "(" && tokens[i + 1] == "define-fun" {
            let sym = tokens[i + 2].as_str();
            let params_start = i + 3;
            let params_end = skip_sexp(tokens, params_start);
            let body_start = skip_sexp(tokens, params_end);
            if params_end > params_start + 2 {
                helpers.insert(sym, body_start);
            }
        }
        i += 1;
    }

    let mut out = BTreeMap::new();
    let mut i = 0usize;
    while i + 2 < tokens.len() {
        if tokens[i] == "(" && tokens[i + 1] == "define-fun" {
            let sym = tokens[i + 2].as_str();
            if let Some(&orig_name) = rev.get(sym) {
                let j = skip_sexp(tokens, i + 3);
                let body = skip_sexp(tokens, j);
                if let Some((am, _)) = parse_array_sexp(tokens, body, &helpers, 0) {
                    out.insert(orig_name.to_string(), am);
                }
            }
        }
        i += 1;
    }
    out
}

fn parse_array_sexp(
    tokens: &[String],
    i: usize,
    helpers: &FastMap<&str, usize>,
    depth: usize,
) -> Option<(ArrayModel, usize)> {
    if depth > 64 || tokens.get(i).map(String::as_str) != Some("(") {
        return None;
    }
    let head = tokens.get(i + 1)?.as_str();
    match head {
        "store" => {
            let (mut base, next) = parse_array_sexp(tokens, i + 2, helpers, depth + 1)?;
            let idx = parse_bv_sexp(tokens, next)? as u64;
            let val_pos = skip_sexp(tokens, next);
            let val = parse_bv_sexp(tokens, val_pos)? as u8;
            let end = skip_sexp(tokens, i);
            base.entries.insert(idx, val);
            Some((base, end))
        }
        "(" if tokens.get(i + 2).map(String::as_str) == Some("as")
            && tokens.get(i + 3).map(String::as_str) == Some("const") =>
        {
            let as_end = skip_sexp(tokens, i + 1);
            let default = parse_bv_sexp(tokens, as_end)? as u8;
            let end = skip_sexp(tokens, i);
            Some((
                ArrayModel {
                    default,
                    entries: BTreeMap::new(),
                },
                end,
            ))
        }
        "_" if tokens.get(i + 2).map(String::as_str) == Some("as-array") => {
            let fn_name = tokens.get(i + 3)?.as_str();
            let body = *helpers.get(fn_name)?;
            let am = parse_ite_array_body(tokens, body, depth + 1)?;
            Some((am, skip_sexp(tokens, i)))
        }
        "lambda" => {
            let body = skip_sexp(tokens, i + 2);
            let am = parse_ite_array_body(tokens, body, depth + 1)?;
            Some((am, skip_sexp(tokens, i)))
        }
        _ => None,
    }
}

fn parse_ite_array_body(tokens: &[String], i: usize, depth: usize) -> Option<ArrayModel> {
    if depth > 64 {
        return None;
    }
    if let Some(v) = parse_bv_sexp(tokens, i) {
        return Some(ArrayModel {
            default: v as u8,
            entries: BTreeMap::new(),
        });
    }
    if tokens.get(i).map(String::as_str) != Some("(")
        || tokens.get(i + 1).map(String::as_str) != Some("ite")
    {
        return None;
    }
    let cond = i + 2;
    let then_pos = skip_sexp(tokens, cond);
    let else_pos = skip_sexp(tokens, then_pos);
    let mut am = parse_ite_array_body(tokens, else_pos, depth + 1)?;
    // Parse `(= x!0 <bv>)` or `(= <bv> x!0)`.
    if tokens.get(cond).map(String::as_str) == Some("(")
        && tokens.get(cond + 1).map(String::as_str) == Some("=")
    {
        let a_pos = cond + 2;
        let b_pos = skip_sexp(tokens, a_pos);
        let idx = parse_bv_sexp(tokens, a_pos).or_else(|| parse_bv_sexp(tokens, b_pos));
        if let (Some(k), Some(v)) = (idx, parse_bv_sexp(tokens, then_pos)) {
            am.entries.insert(k as u64, v as u8);
        }
    }
    Some(am)
}

fn skip_sexp(tokens: &[String], mut i: usize) -> usize {
    if i >= tokens.len() {
        return i;
    }
    if tokens[i] != "(" {
        return i + 1;
    }
    let mut depth = 0usize;
    while i < tokens.len() {
        if tokens[i] == "(" {
            depth += 1;
        } else if tokens[i] == ")" {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return i + 1;
            }
        }
        i += 1;
    }
    i
}

fn parse_bv_sexp(tokens: &[String], i: usize) -> Option<u128> {
    let tok = tokens.get(i)?;
    if let Some(hex) = tok.strip_prefix("#x") {
        // HYGIENE: malformed hex token in Z3 output yields None
        return u128::from_str_radix(hex, 16).ok();
    }
    if let Some(bin) = tok.strip_prefix("#b") {
        // HYGIENE: malformed binary token in Z3 output yields None
        return u128::from_str_radix(bin, 2).ok();
    }
    if tok == "("
        && tokens.get(i + 1).map(String::as_str) == Some("_")
        && let Some(bv_tok) = tokens.get(i + 2)
        && let Some(dec) = bv_tok.strip_prefix("bv")
    {
        // HYGIENE: malformed decimal bitvector token in Z3 output yields None
        return dec.parse::<u128>().ok();
    }
    None
}
