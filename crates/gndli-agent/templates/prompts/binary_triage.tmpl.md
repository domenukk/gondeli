---
name: binary_triage
description: Triage loaded binary dossier, priority functions, imports, and strings for firmware bring-up and defect analysis.
params:
  - target_id = untrusted str
  - format = untrusted str
  - arch = untrusted str
  - endian = untrusted str
  - revision = int
  - functions_count = int
  - symbols_count = int
  - top_functions = list(name = untrusted str, entry = untrusted str, size = int)
  - imports = list(name = untrusted str, addr = untrusted str)
  - suspicious_strings = list(addr = untrusted str, reason = untrusted str, value = untrusted str)
  - focus = untrusted str := "firmware bring-up and memory safety"
  - allow_decomp = bool := false
---

# Gondeli Binary Triage Dossier

- **Target:** `{{ target_id }}` (rev `{{ revision }}`)
- **Binary:** {{ format }} / {{ arch }} ({{ endian }})
- **Counts:** {{ functions_count }} functions, {{ symbols_count }} symbols
- **Requested Focus:** {{ focus }}

## Priority Functions

> {% for func in top_functions %}

- `{{ func.entry }}` `{{ func.name }}` ({{ func.size }} bytes)

> {% else %}

- *(no non-thunk functions discovered yet)*

> {% /for %}

## Imports

> {% for imp in imports %}

- `{{ imp.addr }}` `{{ imp.name }}`

> {% else %}

- *(no imports recorded)*

> {% /for %}

## Suspicious Strings

> {% for item in suspicious_strings %}

- `{{ item.addr }}` [{{ item.reason }}]: {{ item.value }}

> {% else %}

- *(no suspicious strings matched)*

> {% /for %}

## Recommended Workflow

> {% if allow_decomp %}

1. Inspect priority functions with `disasm` (`action="disasm"|"ir"|"pcode"`) or `decomp`.
2. Run `query` (`action="cwe_scan"`, `promote_f3=true`), `emu` (`sanitize="asan,ubsan"`), and `verify` (`action="rungs"`, `rungs=["f0"]`) to establish baseline accounting.
3. Commit verified names, types, and comments via `mutate` (`action="batch"`).

> {% else %}

1. Inspect priority functions via `disasm` (`action="ir"` or `action="pcode"`) and `query` (`action="cpg_slice"` or `action="crypto_scan"`).
2. Exercise execution and peripheral paths with `emu` (`sanitize="asan,ubsan"`), `sys` (`kasan=true`), `agents` (`action="rehost"`), and `patch` (`action="rewrite"`).
3. Scan and compare features with `query` (`action="cwe_scan"`, `promote_f3=true`), `diff`, and `verify` (`action="rungs"`, `rungs=["f0"]`), then commit verified symbols/types via `mutate` (`action="batch"`).

> {% /if %}
