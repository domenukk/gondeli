---
name: vuln_audit
description: Audit CWE defects and promote F1 candidates to concrete F3 findings with grounded identifiers.
params:
  - target_id = untrusted str
  - arch = untrusted str
  - revision = int
  - total_findings = int
  - focus_cwe = untrusted str := "all"
  - findings = list(id = untrusted str, rule_id = untrusted str, cwe = untrusted str, severity = untrusted str, fidelity = untrusted str, site_addr = untrusted str, message = untrusted str)
  - allow_decomp = bool := false
---

# Gondeli Vulnerability Audit Brief

- **Target:** `{{ target_id }}` ({{ arch }}, rev `{{ revision }}`)
- **Total Findings:** {{ total_findings }}
- **CWE Filter:** {{ focus_cwe }}

## Candidate Findings

> {% for finding in findings %}

- **{{ finding.rule_id }}** ({{ finding.cwe }}, {{ finding.severity }}, {{ finding.fidelity }}) at `{{ finding.site_addr }}` [`{{ finding.id }}`]: {{ finding.message }}

> {% else %}

- *(no findings recorded yet — run `query` with `action="cwe_scan"` first)*

> {% /for %}

## Audit & Promotion Steps

> {% if allow_decomp %}

1. Inspect candidate sites with `decomp` or `disasm` (`action="ir"|"pcode"`) and check reachability via `query` (`action="symbex"` or `action="taint_concolic"`).
2. Promote concrete sinks from `F1` to `F3` using `query` (`action="cwe_scan"`, `promote_f3=true`) or `emu` (`sanitize="asan,ubsan"`).
3. Ground every identifier (`ground_identifiers=true`) and export verified reports via `export` (`action="sarif"`).

> {% else %}

1. Inspect candidate sites via `disasm` (`action="ir"` or `action="pcode"`) and `query` (`action="cpg_slice"`), then verify reachability with `query` (`action="symbex"` or `action="taint_concolic"`).
2. Confirm and promote `F1` findings to `F3` using `query` (`action="cwe_scan"`, `promote_f3=true`), `emu` (`sanitize="asan,ubsan"`), `sys` (`kasan=true`), `agents` (`action="rehost"`), `patch` (`action="rewrite"`), and `diff`.
3. Ground every identifier against symbols and IR/disassembly (`ground_identifiers=true`) and export verified reports via `export` (`action="sarif"`).

> {% /if %}
