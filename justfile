# Gondeli workspace task runner (`just`).
# Intentionally omits `RUSTFLAGS="-D warnings"` so Cargo does not rebuild
# shared dependency fingerprints across `check`, `test`, and `clippy`.

set shell := ["bash", "-euo", "pipefail", "-c"]

wasm_crates := "-p gndli-core -p gndli-loader -p gndli-sleigh -p gndli-specs -p gndli-lift -p gndli-ir -p gndli-decomp -p gndli-emu -p gndli-jit -p gndli-query -p gndli-web -p gndli-sandbox-launch"

# List available recipes.
default:
    @just --list

# Fast type-check across the workspace, optional features, and C11 FFI header.
check:
    cargo check --workspace --all-targets
    cargo check -p gndli-system --all-features --all-targets
    cargo check -p gndli-system -p gndli-agent -p gndli-cli --features dynamic-plugins --all-targets
    cargo check -p gndli-agent -p gndli-cli --features lua-jit --all-targets
    cc -std=c11 -Werror -pedantic -Wall -Wextra -fsyntax-only -x c crates/gndli-ffi/include/gondeli.h

# Run clippy with `-D warnings` across all targets, print_stderr on lib/bins, and optional features.
clippy:
    cargo clippy --workspace --all-targets -- -D warnings
    cargo clippy --workspace --lib --bins -- -D clippy::print_stderr -D warnings
    cargo clippy -p gndli-loader --all-features --all-targets -- -D warnings
    cargo clippy -p gndli-jit --no-default-features --features cit-runtime --all-targets -- -D warnings
    cargo clippy -p gndli-system --all-features --all-targets -- -D warnings
    cargo clippy -p gndli-lua --no-default-features --all-targets -- -D warnings
    cargo clippy -p gndli-agent --features vcs-jj,lua,polyglot --all-targets -- -D warnings
    cargo clippy -p gndli-agent -p gndli-cli --features lua --all-targets -- -D warnings
    cargo clippy -p gndli-agent -p gndli-cli --features lua-jit --all-targets -- -D warnings
    cargo clippy -p gndli-cli --features pdb --lib --bins -- -D warnings
    cargo clippy -p gndli-system -p gndli-agent -p gndli-cli --features dynamic-plugins --all-targets -- -D warnings

# Build workspace API documentation with `-D warnings`.
doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Verify Rust formatting across the workspace.
fmt:
    cargo fmt --all -- --check

# Compile and run all workspace tests under the 1 GiB process-tree RSS guard.
test:
    cargo test --workspace --no-run
    python3 scripts/check_rss.py --mode tree --max-mb 1024 -- cargo test --workspace

# Run ISA-backed SLEIGH/lift/IR/decomp tests (requires GONDELI_SLEIGH_DIR).
test-sleigh:
    : "${GONDELI_SLEIGH_DIR:?set GONDELI_SLEIGH_DIR to a Ghidra/Processors directory}"
    cargo test -p gndli-sleigh -p gndli-lift -p gndli-ir -p gndli-decomp --no-run
    python3 scripts/check_rss.py --mode tree --max-mb 1024 -- cargo test -p gndli-sleigh -p gndli-lift -p gndli-ir -p gndli-decomp

# Verify wasm32 / wasip1 / wasip2 / thumbv7em portability and `gndli-core` no_std + alloc.
wasm:
    cargo check {{wasm_crates}} --target wasm32-unknown-unknown
    cargo check -p gndli-system --no-default-features --target wasm32-unknown-unknown
    cargo check -p gndli-jit --no-default-features --features cit-runtime --target wasm32-unknown-unknown
    cargo check -p gndli-lua --target wasm32-unknown-unknown
    cargo check -p gndli-lua --no-default-features --target wasm32-unknown-unknown
    cargo check -p gndli-agent --features lua --lib --target wasm32-unknown-unknown
    cargo check -p gndli-core --no-default-features --target wasm32-unknown-unknown
    cargo check -p gndli-core --no-default-features --target thumbv7em-none-eabihf
    cargo check -p gndli-core --no-default-features --target wasm32-wasip1
    cargo check -p gndli-loader --target wasm32-wasip1
    cargo check -p gndli-core --no-default-features --target wasm32-wasip2
    cargo check -p gndli-loader --target wasm32-wasip2
    cargo check -p gndli-web --target wasm32-wasip2

# Type-check the full workspace for `x86_64-unknown-linux-musl` with `-D warnings`.
musl:
    RUSTFLAGS="-D warnings" cargo check --workspace --target x86_64-unknown-linux-musl

# Build release `gndli-ffi` and run the Python `ctypes` binding test suite.
python:
    cargo build --release -p gndli-ffi && GNDLI_FFI_LIB="$PWD/target/release/libgndli_ffi.so" python3 -B -m unittest discover -s python/tests -v

# Check C11 FFI header and generated CLI docs parity.
check-docs:
    cc -std=c11 -Werror -pedantic -Wall -Wextra -fsyntax-only -x c crates/gndli-ffi/include/gondeli.h
    cargo run -p gndli-cli --bin gndli -- project check-docs

# Run static hygiene, LOC cap, evasion-pattern, print_stderr, Gate P+, web TS, typed-JSON, and crate-layer DAG checks.
hygiene:
    python3 scripts/lint_hygiene.py --check-print-stderr --gate-p-plus --check-web-ts --check-typed-json

# Run `cargo-deny` license, ban, and source checks (root, `--all-features`, `fuzz/`, `platforms/`).
deny:
    @command -v cargo-deny >/dev/null 2>&1 || { echo "cargo-deny is not installed (cargo install --locked cargo-deny)" >&2; exit 1; }
    cargo-deny --config deny.toml check licenses bans sources
    cargo-deny --config deny.toml --all-features check licenses bans sources
    @if [[ -d "${CARGO_HOME:-$HOME/.cargo}/advisory-dbs" ]] && [[ -n "$(ls -A "${CARGO_HOME:-$HOME/.cargo}/advisory-dbs" 2>/dev/null)" ]]; then cargo-deny --config deny.toml --offline check advisories; fi
    @if [[ -f fuzz/Cargo.toml ]]; then cargo-deny --config deny.toml --manifest-path fuzz/Cargo.toml check licenses bans sources && cargo-deny --config deny.toml --manifest-path fuzz/Cargo.toml --all-features check licenses bans sources; fi
    @if [[ -f platforms/Cargo.toml ]]; then cargo-deny --config deny.toml --manifest-path platforms/Cargo.toml check licenses bans sources; fi

# Format, clippy, wasm32, test, and audit the `platforms/` sub-workspace.
platforms:
    cd platforms && cargo fmt --all -- --check && cargo clippy --workspace --all-targets -- -D warnings && cargo clippy --workspace --lib --bins -- -D clippy::print_stderr -D warnings && cargo check --workspace --exclude gndli-plat-cli --target wasm32-unknown-unknown && cargo test --workspace -- --test-threads=2

# Format, clippy, and test the `fuzz/` sub-workspace.
fuzz:
    cd fuzz && cargo fmt -- --check && cargo clippy --all-targets -- -D warnings && cargo clippy --all-targets --features lua -- -D warnings && cargo clippy --lib --bins --features lua -- -D clippy::print_stderr -D warnings && cargo test --features lua -- --test-threads=2

# Verify Lean 4 formal proofs and kernel axiom discipline.
formal:
    python3 formal/verify_lean.py

# Build release `gndli` CLI binary.
build:
    cargo build --release -p gndli-cli

# Build release `gndli` and install BusyBox-style `gndli-*` multi-call links (incl. `gndli-run`) into `dest`.
install-links dest="$HOME/.local/bin":
    cargo build --release -p gndli-cli && ./target/release/gndli spec install-bins --dest "{{dest}}" --force

# Run the hillclimb scoreboard gate check (forwards extra arguments).
scoreboard *args='--check':
    @if [[ ! -f scripts/hillclimb_scoreboard.py ]]; then echo "scripts/hillclimb_scoreboard.py not found" >&2; exit 1; fi
    python3 scripts/hillclimb_scoreboard.py {{args}}

# Probe installed local build, cross-compilation, emulation, and verification tools.
probe-tools:
    @for tool in \
        cargo rustc rustup cargo-deny just \
        gcc clang aarch64-linux-gnu-gcc arm-linux-gnueabihf-gcc riscv64-linux-gnu-gcc \
        objdump readelf nm gdb gdb-multiarch \
        qemu-x86_64 qemu-aarch64 qemu-arm qemu-riscv64 \
        wasmtime node z3 bitwuzla analyzeHeadless slacomp sleigh_opt upx \
        python3 bwrap lean nanoda_bin; do \
        if path="$(command -v "$tool" 2>/dev/null)"; then \
            printf '  [ok]      %-24s %s\n' "$tool" "$path"; \
        else \
            printf '  [missing] %-24s\n' "$tool"; \
        fi; \
    done
