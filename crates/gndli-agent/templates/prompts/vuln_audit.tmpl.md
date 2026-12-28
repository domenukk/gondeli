---
name: vuln_audit
description: Guided vulnerability audit and F1-to-F3 promotion workflow prompt with quarantined binary findings.
params:
  - target_id = untrusted str
  - arch = untrusted str
  - revision = int
  - total_findings = int
  - focus_cwe = untrusted str := "all"
  - findings = list(id = untrusted str, rule_id = untrusted str, cwe = untrusted str, severity = untrusted str, fidelity = untrusted str, site_addr = untrusted str, message = untrusted str)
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

1. Prioritize high-severity `F1` findings and verify reachability with `query` (`action="symbex"` or `action="taint_concolic"`).
2. Promote concrete sinks from `F1` to `F3` using `query` (`action="cwe_scan"`, `promote_f3=true`) or bounded emulation (`emu`).
3. Ground every identifier before reporting (`ground_identifiers=true`) and export verifiable reports via `export` (`action="sarif"`).
