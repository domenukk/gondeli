//! Deterministic CLI subcommand documentation generator and help strings supporting
//! `GNDLI_UPDATE_CLI_DOCS=1`.

use std::fmt::Write as _;

use crate::args::ALL_SUBCOMMANDS;

/// Emulation-first display order for top-level help and `docs/CLI.md` generation.
const COMMAND_GROUPS: &[(&str, &[&str])] = &[
    (
        "Emulation & Rehosting",
        &["run", "emu", "sys", "world", "rehost", "debug"],
    ),
    (
        "Bug Finding & Instrumentation",
        &["fuzz", "rewrite", "patch", "asm", "query", "diff", "verify"],
    ),
    (
        "Projects, Specs & Servers",
        &["project", "spec", "serve", "mcp", "web", "collab"],
    ),
    (
        "Inspection & Static Analysis",
        &[
            "info",
            "load",
            "disasm",
            "objdump",
            "ir",
            "unpack",
            "decompile",
        ],
    ),
];

/// Return formatted help text for the CLI or a specific subcommand.
#[must_use]
pub fn usage(topic: Option<&str>) -> &'static str {
    match topic {
        Some("info") => {
            "Usage: gndli info <binary> [--base HEX] [--arch NAME] [--scan-pattern PAT]... [--json]\n"
        }
        Some("load") => {
            "Usage: gndli load <binary> [--wal PATH] [--base HEX] [--arch NAME] [--type-archive PATH] [--fid-db PATH] [--json]\n"
        }
        Some("disasm") => concat!(
            "Usage: gndli disasm <binary> [--func NAME|ADDR] [--arch NAME] [--count N] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--json]\n",
            "       gndli disasm --arch NAME|LANG_ID (--hex HEX | --stdin) [--addr HEX] [--count N] [--syntax sleigh|intel|att] [--mode arm|thumb|16|32|64|le|be] [--detail] [--pcode] [--skip-data] [--sleigh-dir DIR] [--cache DIR] [--json]\n",
        ),
        Some("ir") => {
            "Usage: gndli ir <binary> [--func NAME|ADDR|all] [--raw|--opt|--pcode] [--count N] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--json]\n"
        }
        Some("decompile") => {
            "Usage: gndli decompile <binary> [--func NAME|ADDR|all] [--format c|rs|json|export-c|export-rs] [--static-stdlib-mode keep|extern|idiomatic] [--out DIR] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--type-archive PATH] [--prefix P]\n"
        }
        Some("emu") => concat!(
            "Usage: gndli emu <binary> [--entry HEX] [--max-insns N] [--jit] [--gdb HOST:PORT] [--gdb-source DIR]\n",
            "         [--strace[=raw|decode|summary]] [--trace-blocks] [--drcov PATH] [--jit-stats] [--jit-debug]\n",
            "         [--record-ttd] [--taint] [--taint-reg REG]... [--taint-sink-reg REG]...\n",
            "         [--sanitize asan|msan|mte|scs|tsan|ubsan|lsan[,...]]\n",
            "         [--alloc-mode native|redzone|guard|guard-underflow] [--deep-alloc-detect] [--alloc-fn SPEC]...\n",
            "         [--ubsan-align] [--ubsan-trap]\n",
            "         [--ltrace] [--frontiers] [--dump-blocks]\n",
            "         [--attack none|rowhammer|weakmem|glitch|ct|spectre|dma-toctou|stale-iotlb|revizor]\n",
            "         [--env KEY=VAL]... [--lua-script PATH | --lua-path PATH] [--lua-fuel N] [--lua-memfs | --lua-dir DIR]\n",
            "         [--sleigh-dir DIR] [--cache DIR] [--secure] [--json] [-- ARGS...]\n",
        ),
        Some("run") => crate::commands_run::RUN_USAGE,
        Some("sys") => concat!(
            "Usage: gndli sys <board> [--image BIN] [--entry HEX] [--quanta N] [--max-steps N] [--timeout-ms MS]\n",
            "         [--max-ram-mb MB] [--jit] [--gdb HOST:PORT] [--gdb-source DIR]\n",
            "         [--el2] [--smp N] [--exec-mode el1|el2] [--kernel PATH] [--initrd PATH] [--cmdline STR] [--dtb PATH]\n",
            "         [--tap IFACE] [--slirp] [--share-9p DIR[:ro|:rw]] [--plugin PATH[@HEX_ADDR]]... [--workbench-ws HOST:PORT]\n",
            "         [--interactive] [--display WxH] [--simplefb] [--record-ttd] [--kasan] [--kmsan] [--ktsan] [--kmemleak]\n",
            "         [--attack none|glitch|rowhammer|weakmem|spectre|dma-toctou|stale-iotlb|revizor]\n",
            "         [--lua FILE | --lua-script FILE|INLINE | --lua-path PATH] [--lua-fuel N] [--lua-memfs | --lua-dir DIR]\n",
            "         [--sleigh-dir DIR] [--cache DIR] [--secure] [--secure-os] [--json]\n",
            "Boards: aarch64_virt, aarch64_virt_el2, arm_virt, riscv64_virt, cortex_m33_tz, dual_chip_soc, x86_64_pc\n",
            "Note: --tap, --slirp, --share-9p, --plugin, --jit, --gdb, --workbench-ws, and --lua-dir are forbidden under --secure.\n",
        ),
        Some("world") => crate::args_world::WORLD_USAGE,
        Some("query") => concat!(
            "Usage: gndli query [<binary>] (--file Q | --expr E | --cwe-scan [--promote-f3] | --symbex-target FN[:ADDR] | --symbex-snapshot SEED.json [--target-addr HEX] [--symbolic-reg REG] [--verify-replay] | --taint-concolic [--target-addr HEX] | --cpg-slice ADDR [--dir backward|forward|both] [--func FN] [--max-hops N] [--max-nodes N] [--max-edges N] | --rop [--max-prefix N] [--max-gadgets N] | --crypto-scan | --fleet DIR [--expr E | --cwe-scan]) [--format text|json|sarif] [--sleigh-dir DIR] [--cache DIR] [--z3|--bitwuzla] [--secure] [--json]\n",
            "  --promote-f3      Promote --cwe-scan findings from F1 to F2/F3 using PltStubHandler + SinkOracle\n",
            "  --taint-concolic  Run taint-guided concolic exploration with LUT auto-concretization\n",
            "  --cpg-slice ADDR  Extract a bounded backward/forward Code Property Graph slice seeded at ADDR\n",
            "  --rop             Scan executable segments for ROP/JOP/syscall tail gadgets (x86_64/AArch64/RISC-V)\n",
            "  --crypto-scan     Scan loaded segments for well-known cryptographic constants (AES/SHA/ChaCha/CRC/Curve25519)\n",
            "  --fleet DIR       Query a persisted read-only FleetIndex directory (<binary> is omitted)\n",
            "  --format          Output format: text, json, or sarif (SARIF 2.1.0 requires --cwe-scan)\n",
            "  --z3              Use external z3 SMT solver for --symbex-target/--taint-concolic or --cwe-scan --promote-f3 (plain static GNDQL/CWE queries do not invoke SMT)\n",
        ),
        Some("verify") => concat!(
            "Usage: gndli verify <binary> [--rungs f0,f1,f2,f3,f4,f5] [--func NAME|ADDR] [--candidate NAME|ADDR] [--z3] [--recomp [--profile faithful|c11|rust2024] [--unverified-source] [--oracle-bin PATH [--qemu PATH] --oracle-case ARGS... [--oracle-timeout-ms N]]] [--sleigh-dir DIR] [--cache DIR] [--secure] [--no-decompile] [--json]\n",
            "  --f3-input NAME=V[,NAME=V]...  F3 differential input vector (argN or register names; repeatable)\n",
            "  --max-insns N                  Per-run instruction budget for F3/F4\n",
            "  --f4-checkpoint N              F4 TTD checkpoint interval\n",
            "  --f4-orig PATH --f4-cand PATH  Compare pre-recorded TtdParityRun JSON files for F4\n",
            "  --oracle-bin PATH              External qemu-user reference oracle for --recomp (forbidden with --secure)\n",
        ),
        Some("diff") => concat!(
            "Usage: gndli diff <bin_a> <bin_b> [--mode fast|bsim] [--fid-db PATH] [--secure] [--json]\n",
            "  --fid-db PATH     FID database (JSON FidIndex or reference binary): seeds LIB:* demarcations and enables the BSim FidMatch stage\n",
        ),
        Some("unpack") => concat!(
            "Usage: gndli unpack <input> --out <output> [--transform NAME[:ARG]]... [--secure] [--json]\n",
            "  --transform       Apply an ordered payload transform stage (repeatable, max 16; without it UPX auto-unpack runs)\n",
            "                    NAME: upx|xor|zlib|gzip|slice|ihex|srec|uf2|uimage|esp_idf|fit|emulate_unpack|lua\n",
            "                    ARG:  key=value[,key=value] (e.g. slice:offset=16,len=256); xor:HEXKEY and fit:IMAGE shorthands\n",
            "                    Example: --transform xor:5a --transform zlib --transform uimage\n",
        ),
        Some("patch") => concat!(
            "Usage: gndli patch <input> [--out <output>] (--at HEX (--hex HEX | --asm \"...\" | --nop-len N | --detour HEX) | --apply PATCH | --inject NAME (--hex HEX | --payload-file PATH) [--perms r|rw|rx|rwx] | --caves)\n",
            "         [--bps-out PATH] [--ips-out PATH] [--patch-mode in-place|grow-segment] [--file-offset] [--fat-slice IDX]\n",
            "         [--dry-run] [--expected-blake3 HEX] [--backup] [--verify] [--min-len N] [--arch NAME] [--sleigh-dir DIR] [--cache DIR] [--secure] [--json]\n",
        ),
        Some("rewrite") => crate::commands_rewrite::REWRITE_USAGE,
        Some("asm") => {
            "Usage: gndli asm --arch <NAME|LANG_ID> [--addr HEX] [--file PATH|-] [--format hex|raw|c|py|json] [--sleigh-asm[=BOOL]] [--verify[=BOOL]] [--sleigh-dir DIR] [--cache DIR] [\"<insn>\"] [--secure] [--json]\n"
        }
        Some("fuzz") => {
            "Usage: gndli fuzz <binary> [--engine builtin|libafl] [--entry HEX] [--at HEX] [--run-until HEX] [--from-snapshot FILE] [--stop-at HEX] [--input-at HEX] [--input-len-reg REG] [--input-max-len N] [--max-iters N] [--max-insns N] [--seed N] [--jit] [--no-calibration] [--no-cmplog] [--colorization] [--no-tokens] [--no-splice] [--power-schedule fast|explore|exploit] [--stop-on-crash] [--sleigh-dir DIR] [--cache DIR] [--secure] [--json]\n"
        }
        Some("rehost") => concat!(
            "Usage: gndli rehost <binary> [--board aarch64_virt|aarch64_virt_el2|arm_virt|riscv64_virt|cortex_m33_tz|dual_chip_soc|x86_64_pc]\n",
            "         [--profile FILE] [--load-addr HEX] [--entry HEX] [--uart-base HEX] [--max-rounds N] [--steps-per-round N]\n",
            "         [--target-output STR] [--out PATH] [--profile-format json|toml] [--fuzz-config-out PATH]\n",
            "         [OBSERVABILITY/LUA FLAGS] [--sleigh-dir DIR] [--cache DIR] [--secure] [--json]\n",
            "  Note: shared observability/Lua flags parse uniformly; unsupported flags fail closed with exit 2.\n",
        ),
        Some("serve") => concat!(
            "Usage: gndli serve <mcp|web|collab|world|daemon> [ARGS...]\n",
            "  mcp    [--profile v2|full|ghidra-compat] [MCP FLAGS...]  (defaults to --profile v2; 16 compact tools)\n",
            "  web    [--bind 127.0.0.1:8080] [WEB FLAGS...]            (loopback static web workbench HTTP server)\n",
            "  collab [--bind 127.0.0.1:8765] [COLLAB FLAGS...]         (loopback WebSocket collaboration relay)\n",
            "  world  <spec.toml|json> [--bind 127.0.0.1:8090] [ARGS...] (alias for `gndli world serve`)\n",
            "  daemon [--target ID] [--bind ADDR] [--registry PATH [--prune-older-than SECS]] [--tap-socket PATH] [--dry-run]\n",
            "  Note: `gndli serve mcp` defaults to --profile v2 (16 compact tools); `gndli mcp` defaults to --profile full (31 tools).\n",
        ),
        Some("project") => concat!(
            "Usage: gndli project <info|source-mount|source-list|source-unmount|source-audit|check-docs|annotate|vcs|index|check|workspace> [ARGS...]\n",
            "  info <binary> [--base HEX] [--arch NAME] [--json]\n",
            "  source-mount <binary> --root DIR [--id ID] [--role ROLE] [--license LIC] [--path-remap FROM=TO]... [--project DIR] [--json]\n",
            "  source-list --project DIR [--exclude-source-role ROLE]... [--json]\n",
            "  source-unmount --project DIR --id ID [--json]\n",
            "  source-audit <binary> --root DIR [--scope binary|source|both] [--func FN] [--path-remap FROM=TO]... [--exclude-source-role ROLE] [--tier-a FILE.json] [--layouts FILE.json] [--jni FILE.json] [--align FILE:LINE=FUNC]... [--allow-tier-b [--compile-commands FILE]] [--r8-mapping PATH] [--supply-chain PATH] [--sleigh-dir DIR] [--cache DIR] [--json]\n",
            "    (--allow-tier-b runs compile_commands.json entries inside bwrap and is rejected under --secure)\n",
            "  check-docs [--path docs/CLI.md] [--update] [--secure] [--json]\n",
            "  workspace init [--project DIR] [--name NAME] [--json]\n",
            "  workspace add-target [--project DIR] --id ID --binary PATH [--label TEXT] [--role ROLE] [--base HEX] [--entry HEX] [--json]\n",
            "  workspace resolve [--project DIR] --addr TARGET:HEX [--json]\n",
            "    (workspace init/add-target write the project and are rejected under --secure)\n",
        ),
        Some("mcp") => {
            "Usage: gndli mcp [--profile v2|full|ghidra-compat] [--tools core,static,decomp,dynamic,query,patch,agents] [--max-bytes N] [--sleigh-dir DIR] [--cache DIR] [--lift-cache-dir DIR] [--secure] [--no-decompile]\n"
        }
        Some("collab") => {
            "Usage: gndli collab [--bind 127.0.0.1:8765] [--max-clients 32] [--project DIR] [--token SECRET] [--allow-origin ORIGIN]... [--require-origin] [--allow-non-loopback] [--max-payload BYTES] [--rate-limit-per-sec N] [--secure] [--json]\n"
        }
        Some("web") => {
            "Usage: gndli web [--bind 127.0.0.1:8080] [--static-dir crates/gndli-web/web] [--wasm PATH] [--isa-dir DIR] [--isa-cache-dir DIR] [--kernels-dir DIR] [--allow-non-loopback] [--no-decompile] [--secure] [--json]\n"
        }
        Some("debug") => {
            "Usage: gndli debug rca <binary> [--crash-addr HEX] [--entry HEX] [--max-insns N] [--sleigh-dir DIR] [--cache DIR] [--secure] [--json]\n"
        }
        Some("spec") => concat!(
            "Usage: gndli spec <validate|check-frozen|render> <model.json> [--probe PROBE.json] [--base BASE.json] [--out PATH] [--secure] [--json]\n",
            "       gndli spec install <src-dir> [--dest DIR] [--expected-blake3 HEX] [--json]\n",
            "       gndli spec fetch <bundle-or-dir> [--dest DIR] [--expected-blake3 HEX] [--manifest FILE] [--verify-only] [--secure] [--json]\n",
            "       gndli spec fetch --remote <family|all> [--dest DIR] [--secure] [--json]\n",
            "       gndli spec install-bins [--dest DIR] [--mode symlink|hardlink|copy] [--force] [--dry-run] [--json]\n",
        ),
        Some("objdump") => concat!(
            "Usage: gndli objdump [-d|-D|--disassemble[=SYM]] [-f] [-h] [-p] [-s] [-t] [-T] [-r] [-C] [-S] [-x] [-w] [-z] [--no-show-raw-insn] [--prefix-addresses]\n",
            "         [-j SEC|--section=SEC]... [-M intel|att|sleigh] [-b binary -m ARCH] [--adjust-vma=HEX] [--start-address HEX] [--stop-address HEX] [--max-insns N] [--rust]\n",
            "         [--sleigh-dir DIR] [--cache DIR] <binary>...\n",
        ),
        _ => concat!(
            "gndli — Gondeli emulation, rehosting, and binary-analysis CLI\n\n",
            "Usage:\n  gndli [OPTIONS] <COMMAND> [ARGS]\n\n",
            "Global options:\n",
            "  -h, --help                Show help text\n",
            "  -V, --version             Show version\n",
            "      --json                Emit structured JSON output\n",
            "      --format FMT          Global output format (table|json|jsonl|sarif)\n",
            "      --secure[=BOOL]       Enable fail-closed Safe Mode (pure Tier-0, zero host writes/net, bounded caps)\n",
            "      --secure-os[=BOOL]    Re-exec inside OS-enforced sandbox (Linux bwrap/Landlock+seccomp, macOS Seatbelt, Windows Job/AppContainer, OpenBSD pledge/unveil; implies --secure)\n",
            "      --no-decompile[=BOOL] Forbid C/Rust decompilation and export (monotonic; allows disasm/ir/pcode)\n\n",
            "Emulation & Rehosting:\n",
            "  run        Run Linux ELF, Windows PE, or macOS Mach-O binaries (--rootfs, --net, --lua, --secure)\n",
            "  emu        Run user-mode emulation (--jit, --gdb, --gdb-source, --drcov, --sanitize)\n",
            "  sys        Boot a full-system board preset (--el2, --smp, --kernel, --max-steps, --timeout-ms, --max-ram-mb, --lua)\n",
            "  world      Run, inspect, or serve a multi-machine deterministic world\n",
            "  rehost     Run autonomous iterative firmware rehosting or replay a saved profile\n",
            "  debug      Run deterministic crash root-cause analysis (`debug rca`)\n\n",
            "Bug Finding & Instrumentation:\n",
            "  fuzz       Run deterministic coverage-guided fuzzing (builtin or libafl)\n",
            "  rewrite    Rewrite an ELF64 (x86_64/AArch64) with PT_LOAD trampoline hooks\n",
            "  patch      Patch a binary on disk, emit BPS1 deltas, or find code caves\n",
            "  asm        Assemble instructions via two-tier MiniAssembler / SleighAssembler\n",
            "  query      Run a GNDQL query or built-in CWE scan (--format sarif)\n",
            "  diff       Deterministically diff two binaries\n",
            "  verify     Evaluate fidelity verification rungs\n\n",
            "Projects, Specs & Servers:\n",
            "  project    Inspect project metadata or external SourceMount overlays\n",
            "  spec       Validate, render, or install SLEIGH specs and multi-call `gndli-*` links\n",
            "  serve      Unified server entry point (`serve mcp|web|collab|world|daemon`)\n",
            "  mcp        Serve stdio MCP v2 JSON-RPC (default full profile; `serve mcp` uses v2)\n",
            "  web        Run the loopback static web workbench server (alias: `serve web`)\n",
            "  collab     Run the RFC 6455 loopback WebSocket relay (alias: `serve collab`)\n\n",
            "Inspection & Static Analysis:\n",
            "  info       Inspect binary format, architecture, counts, and byte patterns\n",
            "  load       Load a binary into ProgramDb (optional WAL)\n",
            "  disasm     Disassemble instructions (binary or standalone Capstone-style --hex/--stdin)\n",
            "  objdump    Drop-in GNU objdump-compatible disassembler and binary inspector\n",
            "  ir         Emit raw/optimized Mid-IR or flat SLEIGH P-Code\n",
            "  unpack     Unpack a UPX (NRV2B/2D/2E) binary via pure-Rust loader\n",
            "  decompile  Decompile to C11, Rust, JSON, export-c, or export-rs\n\n",
            "Environment:\n",
            "  GONDELI_SLEIGH_DIR      Directory containing SLEIGH processor specs\n",
            "  GONDELI_GHIDRA_SLA_DIR  Fallback Ghidra Processors SLEIGH directory\n",
            "  XDG_DATA_HOME           Optional base for offline $XDG_DATA_HOME/gndli/specs (skipped in --secure)\n",
            "  GNDLI_COLLAB_TOKEN   Optional shared bearer token for `gndli collab` (used if --token omitted)\n",
            "  GNDLI_WORLD_TOKEN    Optional shared bearer token for `gndli world serve` (used if --token omitted)\n",
            "  RUST_LOG             Optional tracing filter emitted strictly to stderr (default: warn)\n",
        ),
    }
}

/// Render a canonical markdown appendix section covering any subcommand missing from `existing`,
/// emitted in emulation-first grouped order (followed by any ungrouped `ALL_SUBCOMMANDS` entry).
#[must_use]
pub fn missing_subcommand_sections(existing: &str) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    let mut append_if_missing = |sub: &'static str| {
        let heading = format!("### `{sub}`");
        if !existing.contains(&heading) && !out.iter().any(|(name, _)| *name == sub) {
            let mut block = String::new();
            let _w1 = writeln!(block, "\n### `{sub}`\n");
            let _w2 = writeln!(block, "```text\n{}```", usage(Some(sub)));
            out.push((sub, block));
        }
    };
    for &(_group, members) in COMMAND_GROUPS {
        for &sub in members {
            append_if_missing(sub);
        }
    }
    for &sub in ALL_SUBCOMMANDS {
        append_if_missing(sub);
    }
    out
}

/// Synchronize `existing` `docs/CLI.md` content by appending any missing `ALL_SUBCOMMANDS`
/// heading blocks deterministically (returns `(updated_text, added_count)`).
#[must_use]
pub fn sync_cli_docs(existing: &str) -> (String, usize) {
    let missing = missing_subcommand_sections(existing);
    if missing.is_empty() {
        return (existing.to_string(), 0);
    }
    let mut out = existing.trim_end().to_string();
    let count = missing.len();
    for (_sub, block) in missing {
        out.push_str(&block);
    }
    out.push('\n');
    (out, count)
}
