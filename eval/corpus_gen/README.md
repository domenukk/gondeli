# Gondeli C Evaluation Corpus

Self-contained, deterministic C11 programs used for T2/T3/T6 decompilation (L0/L1/L2 recompilation) and F0–F5 vulnerability verification benchmarks.

## Contents

- `01`–`14`: Core language, data-structure, math, state-machine, control-flow-flattening (CFF), and CRC32/TEA hashing fixtures.
- `15`–`19`: Seeded CWE-style vulnerability fixtures (`CWE-121`, `CWE-190`, `CWE-134`, `CWE-416`, `CWE-078`).
  - **Safe by default:** When invoked with no arguments, every fixture runs a bounded, UB-free deterministic path and prints a stable checksum.
  - **Trigger paths:** Vulnerable sinks are explicitly isolated behind `--trigger` (and `GNDLI_ALLOW_UNSAFE_SINK=1` for `CWE-078`) so static/dynamic analysis and verifier tests can target them without affecting baseline corpus runs.

## Usage

```bash
# Compile across all detected compilers at -O0/-O1/-O2/-O3/-Os (stripped + unstripped)
python3 eval/corpus_gen/build.py

# Record native execution and tool baseline metrics (gitignored output)
python3 eval/bench_baseline.py
```

Outputs are written to `eval/corpus_out/` and `eval/baseline_out/`, both of which are gitignored.
