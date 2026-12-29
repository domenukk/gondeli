---
name: firmware_bringup
description: Non-decompiling workflow to identify, load, extend ISA/MMIO models, and boot unknown firmware images.
params:
  - target_id = untrusted str
  - format = untrusted str
  - arch = untrusted str
  - endian = untrusted str
  - revision = int
  - arch_hint = untrusted str := "auto-detect"
---

# Gondeli Firmware Bring-Up Plan

- **Target:** `{{ target_id }}` (rev `{{ revision }}`)
- **Current Image:** {{ format }} / {{ arch }} ({{ endian }})
- **Architecture Hint:** {{ arch_hint }}

## Bring-Up Steps

1. **Detect layout & open image:** Run `agents` (`action="loader_analyze"` or `action="loader_plan"`) to infer container format, base address, endianness, and ISA, then load into the session with `project` (`action="open"` / `action="load"`).
2. **Extend or patch synthesized instructions mid-run:** Inspect decode gaps via `disasm` (`action="pcode"` or `action="ir"`), or check auto-recorded `decode_problem_id` entries via `agents` (`action="list_fixups"`). When a synthesized instruction has inverted/wrong semantics (e.g., `ADDI` emitting subtraction like `SUBI`), close the loop without resending the whole `.slaspec`:
   - Call `agents` (`action="report_decode_problem"`) to record the failing address and mark it `BlockedBySpec` in the wavefront (emulator `DecodeError` / `UnmodeledOp` exits also record this automatically, deduplicated per `(addr, kind)`).
   - Call `agents` (`action="submit_spec_fixup"`) with `kind: { "patch_constructor": { "match_pattern": "...", "action": "...", "display": "...", "mnemonic": "..." } }` (or `add_instruction` / partial `patch_sleigh_overlay` against the persisted active `SpecModel`, established via `agents(action="spec_synth", apply=true)` or `load_with_spec_model`).
   - Call `agents` (`action="apply_fixup_and_reload"`, `id=<fixup_id>`, optional `probe` vectors) to run full 6-rung validation (rolling back on failure), recompile the active ISA, surgically invalidate only functions whose instructions matched changed constructors via `CtorSemanticHash`, and reset emulation state.
   - Alternatively, attach custom userop handlers in Lua via `cit-lua` `gndli.on_userop`.
3. **Synthesize MMIO peripheral stubs & export bring-up skeletons:** Resolve polling loops and unmapped peripheral registers automatically with `agents` (`action="rehost"`, optionally `export_skeleton=true` to emit a ready-to-run `cit-lua` peripheral + `gndli.on_userop` handler and starter `.slaspec` / `SpecFixupRequest` snippets).
4. **Boot, trace & fuzz:** Execute full-system bring-up via `sys` (`action="boot"`, `kasan=true`) and explore input handlers with `fuzz`.
