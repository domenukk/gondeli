---
name: dynamic_bug_hunt
description: Non-decompiling dynamic defect-discovery workflow combining sanitizers, in-memory guard rewriting, fuzzing, and binary diffing.
params:
  - target_id = untrusted str
  - format = untrusted str
  - arch = untrusted str
  - revision = int
  - functions_count = int
  - focus = untrusted str := "memory safety and input parsers"
---

# Gondeli Dynamic Defect Hunt

- **Target:** `{{ target_id }}` ({{ format }} / {{ arch }}, rev `{{ revision }}`, {{ functions_count }} functions)
- **Focus:** {{ focus }}

## Dynamic Verification Steps

1. **Sanitized emulation & taint tracking:** Run user-mode targets with `emu` (`action="run"`, `sanitize="asan,msan,tsan,ubsan,lsan"`, `taint=true`) or full-system targets with `sys` (`action="boot"`, `kasan=true`, `kmsan=true`).
2. **In-memory guard & trampoline injection:** Harden suspect prologues without modifying disk files via `patch` (`action="rewrite"`) using `stack_canary`, `return_address_guard`, or `custom_machine_code` hooks.
3. **Coverage fuzzing & concrete CWE promotion:** Combine `fuzz`, `query` (`action="cwe_scan"`, `promote_f3=true`, `ground_identifiers=true`), and `query` (`action="taint_concolic"`) to synthesize concrete reproducers.
4. **Feature & revision diffing:** Isolate newly introduced code paths across builds or revisions with `diff` (`action="programs"`, `mode="bsim"`) and `project` (`action="vcs_diff"`, `include_ir=true`).
