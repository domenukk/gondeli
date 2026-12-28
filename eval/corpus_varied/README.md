# Gondeli Varied Multi-Language Evaluation Corpus

Original, self-contained, deterministic programs (`MIT OR Apache-2.0`) covering realistic parsing, compression, cryptography, data structures, graphs, bytecode interpretation, binary framing, and non-C language frontends.

## Programs

### C11 (`-std=c11 -Wall -Wextra -Werror`)

| Program | Category | Highlights |
| --- | --- | --- |
| `v01_json_lexer.c` | `parsing` | Tokenizer, escape unescaping, nested depth tracking, key/value int extraction |
| `v02_lz77.c` | `compression` | Sliding-window LZ77 compressor/decompressor with roundtrip and bounds checks |
| `v03_sha256.c` | `crypto` | FIPS 180-4 SHA-256 and RFC 2104 HMAC-SHA256 across 3 test vectors |
| `v04_min_heap.c` | `data_structures` | Binary min-heap priority queue (`sift_up`, `sift_down`, `push`, `pop`, `heapify`) |
| `v05_regex_lite.c` | `parsing` | Backtracking regex matcher (`^`, `$`, `.`, `*`, `+`, `?`, `[a-z]`, `[^...]`, `\.`) |
| `v06_dijkstra.c` | `graphs` | Dijkstra shortest-path on adjacency matrix with predecessor path reconstruction |
| `v07_bin_parser.c` | `parsing` | Bounds-checked binary header, endian helpers, section table, and TLV walker |
| `v08_base64_url.c` | `encoding` | Strict RFC 4648 Base64 codec and percent-encoding URL decoder |
| `v09_stack_vm.c` | `interpreter` | 12-opcode stack bytecode VM with locals, step limit, and bounds checks |
| `v10_ringbuf_crc16.c` | `protocol` | Ring buffer, sync-framed CRC-16/CCITT codec with resync, sliding-window stats |

### Multi-Language

- **C++17 (`v11_cpp_vtable.cpp`, `v12_cpp_templates.cpp`):** Virtual dispatch hierarchies (`Shape`, `Node`) and template containers/algorithms (`StaticVec`, `insertion_sort`, `binary_search_idx`, `fold_left`), compiled with and without `-fno-exceptions`.
- **Rust (`v13_rs_enums.rs`, `v14_rs_slices.rs`):** `enum`/`match`, `Option`/`Result`, iterators, slices, and struct methods.
- **Go (`v15_go_slices.go`, `v16_go_iface.go`):** Slices, sorted map iteration, struct sorting, and interface dispatch with type switches (`CGO_ENABLED=0`).

## Build & Verify

```bash
python3 eval/corpus_varied/build.py
```

- Compiles C11 programs across all detected compilers (`gcc`, `clang`, `aarch64-linux-gnu-gcc`, `arm-linux-gnueabihf-gcc`, `riscv64-linux-gnu-gcc`) at `-O0`, `-O2`, `-O3`, `-Os` (unstripped `*.elf` and stripped `*.stripped.elf`), plus `-static -O2` copies under `eval/corpus_varied_out/static/`.
- Compiles C++17 (`g++` at `-O0`/`-O2`, standard and `-fno-exceptions`), Rust (`rustc` at `-O0`/`-O2`), and Go (`CGO_ENABLED=0`).
- Executes compiled binaries natively or via `qemu-*` to verify exit code `0` and identical stdout across optimization levels and architectures, emitting `eval/corpus_varied_out/manifest.json`.
- `eval/corpus_varied_out/` is gitignored; all paths stored in `manifest.json` are relative to the output directory.
