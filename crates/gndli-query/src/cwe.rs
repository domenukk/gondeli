//! Built-in declarative `GNDQL` CWE and structural security query pack.
//!
//! Every finding produced by static `GNDQL` evaluation is strictly tagged
//! [`FindingFidelity::F1`]. Promotion to `F2` requires an SMT/symbolic witness; promotion
//! to `F3` requires concrete reproduction in `gndli-emu`.

use core::fmt;
use std::collections::BTreeMap;

use gndli_core::Address;
use serde::{Deserialize, Serialize};

use crate::datalog::{FactStore, QueryBudget, run_query};
use crate::error::QueryError;
use crate::value::Atom;

/// Honest verification fidelity rung attached to every [`Finding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum FindingFidelity {
    /// Claim or hypothesis stated with address reference (unverified).
    F0,
    /// Static CFG/dataflow path demonstrated in `ProgramDb` / `GNDQL`.
    F1,
    /// Precondition/bounds checked via abstract interpretation or SMT witness.
    F2,
    /// Concrete witness reproduces target behavior in `gndli-emu` / `gndli-system`.
    F3,
    /// Witness replay confirmed deterministic under TTD (and sanitizer when applicable).
    F4,
    /// Patch/recompilation or cross-target differential confirms root-cause elimination.
    F5,
}

impl fmt::Display for FindingFidelity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::F0 => "F0",
            Self::F1 => "F1",
            Self::F2 => "F2",
            Self::F3 => "F3",
            Self::F4 => "F4",
            Self::F5 => "F5",
        };
        f.write_str(label)
    }
}

/// Severity classification of a security or structural [`Finding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Severity {
    /// Informational diagnostic (e.g. unresolved indirect branch or unmodeled userop).
    Info,
    /// Low-severity hardening or API hygiene observation.
    Low,
    /// Medium-severity weakness or missing mitigation.
    Medium,
    /// High-severity vulnerability candidate.
    High,
    /// Critical vulnerability candidate.
    Critical,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Info => "info",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        };
        f.write_str(label)
    }
}

/// Single deterministic security or structural finding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Finding {
    /// Stable deterministic finding identifier (BLAKE3 prefix of `(rule_id, func_addr, site_addr)`).
    pub id: String,
    /// Rule identifier (e.g. `"CWE-121"`, `"CWE-693/RWX"`, `"UnresolvedIndirect"`).
    pub rule_id: String,
    /// Optional canonical CWE identifier (e.g. `Some("CWE-121")`).
    pub cwe: Option<String>,
    /// Short human-readable title.
    pub title: String,
    /// Severity level.
    pub severity: Severity,
    /// Honest verification fidelity rung (always [`FindingFidelity::F1`] for static `GNDQL`).
    pub fidelity: FindingFidelity,
    /// Enclosing function entry address (or segment start for binary-wide findings).
    pub func_addr: Address,
    /// Specific instruction/call/segment address where the finding occurred.
    pub site_addr: Address,
    /// Concise explanation of the matched condition.
    pub message: String,
    /// Ordered machine-derived evidence strings.
    pub evidence: Vec<String>,
}

/// Declarative `GNDQL` rule belonging to the built-in security query pack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CweRule {
    /// Unique rule identifier.
    pub id: String,
    /// Optional canonical CWE identifier.
    pub cwe: Option<String>,
    /// Short rule title.
    pub title: String,
    /// Default finding severity.
    pub severity: Severity,
    /// `GNDQL` program whose final query selects `(FuncAddr, SiteAddr, Detail)`.
    pub query_src: String,
    /// Human-readable description of what the rule checks.
    pub description: String,
}

const RULE_CWE_121: &str = r#"
// Unbounded `gets` into a stack buffer.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    N = "gets",
    call_arg(F, S, 0, _, _, _, "stack_addr", _).

// `strcpy`/`strcat`/`sprintf`/`vsprintf` writing into a stack buffer with non-const source.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "strcpy|strcat|sprintf|vsprintf"),
    call_arg(F, S, 0, _, _, _, "stack_addr", _),
    call_arg(F, S, 1, false, _, _, _, _).

// `sprintf`/`vsprintf` with constant format containing `%s` and a non-const argument into stack.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "sprintf|vsprintf"),
    call_arg(F, S, 0, _, _, _, "stack_addr", _),
    call_arg(F, S, 1, true, _, _, "const_str", Fmt),
    contains(Fmt, "%s"),
    call_arg(F, S, Idx, false, _, _, _, _),
    Idx >= 2.

// `strcpy`/`strcat` writing an oversized constant string literal into a known-size stack slot.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "strcpy|strcat"),
    call_arg(F, S, 0, _, _, _, "stack_addr", _),
    call_arg_slot_size(F, S, 0, SlotSz),
    call_arg(F, S, 1, true, _, _, "const_str", Txt),
    str_len(Txt, Len),
    Len >= SlotSz.

// `memcpy`/`memmove`/`strncpy`/`strncat` writing into a stack buffer with non-const length.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "memcpy|memmove|strncpy|strncat"),
    call_arg(F, S, 0, _, _, _, "stack_addr", _),
    call_arg(F, S, 2, false, _, _, _, _).

// `memcpy`/`memmove`/`strncpy`/`strncat` writing into a stack buffer with const len > slot size.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "memcpy|memmove|strncpy|strncat"),
    call_arg(F, S, 0, _, _, _, "stack_addr", _),
    call_arg_slot_size(F, S, 0, SlotSz),
    call_arg(F, S, 2, true, Len, _, _, _),
    Len > SlotSz.

select F, S, N from hit(F, S, N).
"#;

const RULE_CWE_190: &str = r#"
rule alloc_size_arg(F, S, N, E) :-
    call_norm(F, S, N),
    matches_any(N, "malloc|alloca"),
    call_arg(F, S, 0, false, _, E, _, _).
rule alloc_size_arg(F, S, N, E) :-
    call_norm(F, S, N),
    N = "calloc",
    call_arg(F, S, 0, false, _, E, _, _).
rule alloc_size_arg(F, S, N, E) :-
    call_norm(F, S, N),
    matches_any(N, "calloc|realloc"),
    call_arg(F, S, 1, false, _, E, _, _).
rule alloc_size_arg(F, S, N, E) :-
    call_norm(F, S, N),
    matches_any(N, "memcpy|memmove|strncpy|read"),
    call_arg(F, S, 2, false, _, E, _, _).

// Demand-driven backward reachability from allocation/copy size args (avoids O(V^2) all-pairs
// `dataflow` transitive closure on large unrolled functions without allocation sinks).
rule alloc_rev(F, S, N, V) :-
    alloc_size_arg(F, S, N, E),
    expr_uses_val(F, E, V).
rule alloc_rev(F, S, N, A) :-
    alloc_rev(F, S, N, B),
    dataflow(F, A, B).

// Arithmetic overflow op (mul/add/shl/trunc) flowing directly into an allocation/copy size arg.
rule hit(F, S, N) :-
    alloc_rev(F, S, N, V),
    arith_overflow_op(F, V, _, _, _).

// Externally parsed integer (strtoul/strtol/atoi/scanf family) flowing into a two-variable
// multiplication (`a * b`), either intra-procedurally or across a direct call boundary.
rule int_src(F, V) :-
    call_norm(F, S, N),
    matches_any(N, "strtoul|strtol|strtoull|strtoll|atoi|atol|atoll|scanf|sscanf|fscanf"),
    call_ret(F, S, V).
rule int_src_reach(F, V) :- int_src(F, V).
rule int_src_reach(F, D) :- int_src_reach(F, S), dataflow(F, S, D).

rule int_src_reach_pos(F, D) :- int_src(F, S), dataflow(F, S, D).
rule int_src_reach_pos(F, D) :- int_src_reach_pos(F, S), dataflow(F, S, D).

rule hit(F, Site, "mul_from_parsed_int") :-
    arith_overflow_op(F, MulV, Site, "mul", true),
    int_src_reach_pos(F, MulV).

rule tainted_callee(Callee) :-
    int_src_reach(Caller, Src),
    call_edge(Caller, CallSite, _, Callee),
    call_arg(Caller, CallSite, _, false, _, E, _, _),
    expr_uses_val(Caller, E, Src).

rule param_reach_pos(F, D) :-
    tainted_callee(F),
    arith_overflow_op(F, _, _, "mul", true),
    def(F, P, _, "param"),
    dataflow(F, P, D).
rule param_reach_pos(F, D) :- param_reach_pos(F, S), dataflow(F, S, D).

rule hit(Callee, Site, "mul_from_parsed_int") :-
    arith_overflow_op(Callee, MulV, Site, "mul", true),
    param_reach_pos(Callee, MulV).

select F, S, N from hit(F, S, N).
"#;

const RULE_CWE_134: &str = r#"
// Format-string argument is not a constant read-only string literal.
rule hit(F, S, N) :-
    format_call(F, S, N, false, _).

// Fallback when callers populate `call_norm`/`call_arg` directly without `format_call`.
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "printf|vprintf"),
    not format_call(F, S, _, _, _),
    call_arg(F, S, 0, _, _, _, Orig, _),
    Orig != "const_str".
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "fprintf|sprintf|vfprintf|vsprintf|dprintf|syslog"),
    not format_call(F, S, _, _, _),
    call_arg(F, S, 1, _, _, _, Orig, _),
    Orig != "const_str".
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "snprintf|vsnprintf"),
    not format_call(F, S, _, _, _),
    call_arg(F, S, 2, _, _, _, Orig, _),
    Orig != "const_str".

select F, S, N from hit(F, S, N).
"#;

const RULE_CWE_416: &str = r#"
rule hit(F, UseSite, Kind) :-
    use_after_call(F, _, "free", UseSite, Kind, _).

rule hit(F, Site2, "double_free") :-
    call_after_call(F, _, "free", Site2, "free", _).

select F, UseSite, Kind from hit(F, UseSite, Kind).
"#;

const RULE_CWE_078: &str = r#"
rule hit(F, S, N) :-
    call_norm(F, S, N),
    matches_any(N, "system|popen|execve|execl|execlp|execvp"),
    call_arg(F, S, 0, _, _, _, Orig, _),
    Orig != "const_str".

select F, S, N from hit(F, S, N).
"#;

const RULE_CWE_693_RWX: &str = r#"
select Start, Start, Name from segment(Start, _, Perms, Name) where Perms = "RWX".
"#;

const RULE_DANGEROUS_API: &str = r#"
select F, S, N from call_norm(F, S, N) where matches_any(N, "gets|mktemp|tmpnam|vsprintf|sprintf|strcpy|strcat").
"#;

const RULE_UNRESOLVED_INDIRECT: &str = r#"
select F, S, Kind from indirect_flow(F, S, Kind, false).
"#;

const RULE_UNMODELED_USEROP: &str = r#"
select F, S, Name from user_op(F, S, Name, "unmodeled")
where not matches_any(Name, "LOCK|UNLOCK|endbr32|endbr64|setISAMode|barrier|fence").
"#;

/// Return the canonical list of built-in `GNDQL` CWE and structural security rules.
#[must_use]
pub fn builtin_cwe_rules() -> Vec<CweRule> {
    vec![
        CweRule {
            id: "CWE-121".to_string(),
            cwe: Some("CWE-121".to_string()),
            title: "Stack-based Buffer Overflow".to_string(),
            severity: Severity::High,
            query_src: RULE_CWE_121.to_string(),
            description: "Unbounded or oversized copy targeting a stack buffer without a safe constant bound.".to_string(),
        },
        CweRule {
            id: "CWE-190".to_string(),
            cwe: Some("CWE-190".to_string()),
            title: "Integer Overflow or Wraparound".to_string(),
            severity: Severity::High,
            query_src: RULE_CWE_190.to_string(),
            description: "Unchecked arithmetic (mul/add/shl/trunc) flowing into an allocation or copy length argument.".to_string(),
        },
        CweRule {
            id: "CWE-134".to_string(),
            cwe: Some("CWE-134".to_string()),
            title: "Externally-Controlled Format String".to_string(),
            severity: Severity::High,
            query_src: RULE_CWE_134.to_string(),
            description: "printf-family call whose format-string argument is not a constant read-only string literal.".to_string(),
        },
        CweRule {
            id: "CWE-416".to_string(),
            cwe: Some("CWE-416".to_string()),
            title: "Use After Free / Double Free".to_string(),
            severity: Severity::Critical,
            query_src: RULE_CWE_416.to_string(),
            description: "Pointer passed to free() is dereferenced, forwarded, or freed again without intervening reassignment.".to_string(),
        },
        CweRule {
            id: "CWE-078".to_string(),
            cwe: Some("CWE-078".to_string()),
            title: "OS Command Injection".to_string(),
            severity: Severity::Critical,
            query_src: RULE_CWE_078.to_string(),
            description: "Command-execution sink (system/popen/exec*) invoked with a non-constant command string.".to_string(),
        },
        CweRule {
            id: "CWE-693/RWX".to_string(),
            cwe: Some("CWE-693".to_string()),
            title: "Writable and Executable Memory Segment (RWX)".to_string(),
            severity: Severity::Medium,
            query_src: RULE_CWE_693_RWX.to_string(),
            description: "Segment is simultaneously mapped READ, WRITE, and EXECUTE (violates W^X).".to_string(),
        },
        CweRule {
            id: "DangerousApi".to_string(),
            cwe: Some("CWE-676".to_string()),
            title: "Use of Potentially Dangerous Function".to_string(),
            severity: Severity::Low,
            query_src: RULE_DANGEROUS_API.to_string(),
            description: "Call to a legacy unbounded string/temp-file API (gets, strcpy, strcat, sprintf, mktemp, tmpnam).".to_string(),
        },
        CweRule {
            id: "UnresolvedIndirect".to_string(),
            cwe: None,
            title: "Unresolved Indirect Control Flow".to_string(),
            severity: Severity::Info,
            query_src: RULE_UNRESOLVED_INDIRECT.to_string(),
            description: "Indirect branch or call whose target could not be statically resolved.".to_string(),
        },
        CweRule {
            id: "UnmodeledUserOp".to_string(),
            cwe: None,
            title: "Unmodeled SLEIGH UserOp".to_string(),
            severity: Severity::Info,
            query_src: RULE_UNMODELED_USEROP.to_string(),
            description: "CALLOTHER user-defined operation defaults to Unmodeled execution fidelity.".to_string(),
        },
    ]
}

/// Evaluate all built-in [`CweRule`]s against `store`, returning deterministically ordered,
/// deduplicated findings strictly tagged [`FindingFidelity::F1`].
pub fn run_cwe_suite(store: &FactStore, budget: &QueryBudget) -> Result<Vec<Finding>, QueryError> {
    let rules = builtin_cwe_rules();
    run_cwe_rules(store, &rules, budget)
}

/// Evaluate a custom slice of [`CweRule`]s against `store`.
pub fn run_cwe_rules(
    store: &FactStore,
    rules: &[CweRule],
    budget: &QueryBudget,
) -> Result<Vec<Finding>, QueryError> {
    let mut dedup: BTreeMap<(String, Address, Address), Finding> = BTreeMap::new();
    for rule in rules {
        let results = run_query(store, &rule.query_src, budget)?;
        let Some(res) = results.last() else {
            continue;
        };
        for row in &res.rows {
            let (Some(a_fn), Some(a_site), Some(a_detail)) = (row.first(), row.get(1), row.get(2))
            else {
                continue;
            };
            let func_addr = atom_to_addr(a_fn);
            let site_addr = atom_to_addr(a_site);
            let detail = match a_detail {
                Atom::Str(s) => s.clone(),
                other => other.to_string(),
            };
            let key = (rule.id.clone(), func_addr, site_addr);
            if let Some(existing) = dedup.get_mut(&key) {
                let ev = format!("detail={detail}");
                if !existing.evidence.contains(&ev) {
                    existing.evidence.push(ev);
                }
                continue;
            }
            let id = make_finding_id(&rule.id, func_addr, site_addr);
            let message = format!("{}: `{detail}` at {site_addr}", rule.title);
            dedup.insert(
                key,
                Finding {
                    id,
                    rule_id: rule.id.clone(),
                    cwe: rule.cwe.clone(),
                    title: rule.title.clone(),
                    severity: rule.severity,
                    fidelity: FindingFidelity::F1,
                    func_addr,
                    site_addr,
                    message,
                    evidence: vec![format!("gndql:{}:{detail}", rule.id)],
                },
            );
        }
    }
    let mut findings: Vec<Finding> = dedup.into_values().collect();
    findings.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.rule_id.cmp(&b.rule_id))
            .then_with(|| a.func_addr.cmp(&b.func_addr))
            .then_with(|| a.site_addr.cmp(&b.site_addr))
    });
    Ok(findings)
}

fn atom_to_addr(atom: &Atom) -> Address {
    match atom {
        Atom::Addr(a) => *a,
        Atom::Uint(u) => Address::new(gndli_core::DEFAULT_RAM_SPACE, *u as u64),
        Atom::Int(i) => Address::new(gndli_core::DEFAULT_RAM_SPACE, *i as u64),
        Atom::Str(_) | Atom::Bool(_) => Address::default(),
    }
}

pub(crate) fn make_finding_id(rule_id: &str, func_addr: Address, site_addr: Address) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"gndli-finding-v1\0");
    h.update(rule_id.as_bytes());
    h.update(&func_addr.space.0.to_le_bytes());
    h.update(&func_addr.offset.to_le_bytes());
    h.update(&site_addr.space.0.to_le_bytes());
    h.update(&site_addr.offset.to_le_bytes());
    let digest = h.finalize();
    let hex = digest.to_hex();
    format!("{}-{}", rule_id, &hex.as_str()[..12])
}
