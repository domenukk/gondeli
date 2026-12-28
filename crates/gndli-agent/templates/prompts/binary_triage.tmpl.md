---
name: binary_triage
description: First-turn binary reverse-engineering triage prompt rendered from active project dossier metadata.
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
  - focus = untrusted str := "general security triage"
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

1. Inspect priority functions with `disasm` or `decomp` (respecting active `--no-decompile` policy).
2. Run `query` (`action="cwe_scan"`) and `verify` (`action="rungs"`, `rungs=["f0"]`) to establish baseline accounting.
3. Commit verified names, types, and comments via `mutate` (`action="batch"`).
