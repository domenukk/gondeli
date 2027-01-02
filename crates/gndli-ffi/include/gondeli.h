/*
 * Gondeli C11 ABI (`gndli-ffi`).
 *
 * SPDX-License-Identifier: MIT OR Apache-2.0
 *
 * Thread safety & ownership:
 * - Sessions are referenced strictly through opaque 64-bit generational handles
 *   (`gndli_handle_t`). Raw Rust pointers are never exposed as session handles.
 *   Handle `0` (`GNDLI_HANDLE_INVALID`) is always invalid. Stale, retired,
 *   forged, and wrong-kind handles return `GNDLI_ERR_INVALID_HANDLE`.
 * - Distinct sessions may be used concurrently from multiple threads; operations
 *   on the same handle are internally serialized.
 * - Errors are stored in thread-local storage and retrieved via
 *   `gndli_last_error()`. Returned error pointers remain valid until the next
 *   FFI call on the same thread.
 * - Heap-allocated NUL-terminated UTF-8 strings written to `out_json` MUST be
 *   released with `gndli_string_free()`. On any non-zero status code, validated
 *   non-null, non-overlapping `out_json` pointers are set to `NULL`.
 *   `gndli_string_free()` is NULL-safe, double-free-safe, and ignores
 *   untracked/foreign pointers.
 * - Input buffers must not exceed `GNDLI_MAX_FFI_BYTES` (256 MiB) and must not
 *   overlap any output pointer parameter.
 */

#ifndef GONDELI_H
#define GONDELI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Expected ABI version returned by `gndli_abi_version()`. */
#define GNDLI_ABI_VERSION 1u

/** Sentinel invalid opaque session handle. */
#define GNDLI_HANDLE_INVALID ((gndli_handle_t)0u)

/** Maximum byte length accepted for a single FFI buffer transfer (256 MiB). */
#define GNDLI_MAX_FFI_BYTES ((size_t)(256u * 1024u * 1024u))

/** Maximum byte span accepted for a single FFI memory map/unmap/protect call (256 MiB). */
#define GNDLI_MAX_FFI_MEM_MAP_BYTES ((uint64_t)(256u * 1024u * 1024u))

/** Maximum byte span accepted for a single FFI memory taint get/set call (16 MiB). */
#define GNDLI_MAX_FFI_TAINT_BYTES ((size_t)(16u * 1024u * 1024u))

/** Opaque ABA-immune generational handle (never a raw pointer). */
typedef uint64_t gndli_handle_t;

/** Status codes returned by `gndli-ffi` functions (0 = success, < 0 = error). */
typedef enum GndliStatus {
    /** Operation completed successfully. */
    GNDLI_OK = 0,
    /** Invalid argument value, misalignment, or overlapping input/output buffer. */
    GNDLI_ERR_INVALID_ARG = -1,
    /** Handle is 0, stale, retired, out of range, or has an unexpected kind tag. */
    GNDLI_ERR_INVALID_HANDLE = -2,
    /** A required pointer argument was NULL. */
    GNDLI_ERR_NULL_POINTER = -3,
    /** A NUL-terminated string argument was not valid UTF-8. */
    GNDLI_ERR_INVALID_UTF8 = -4,
    /** A buffer or string exceeded `GNDLI_MAX_FFI_BYTES`. */
    GNDLI_ERR_TOO_LARGE = -5,
    /** A requested entity (function, symbol, file, or ISA) was not found. */
    GNDLI_ERR_NOT_FOUND = -6,
    /** Input JSON, GNDQL query, binary, or ISA blob failed to parse. */
    GNDLI_ERR_PARSE_ERROR = -7,
    /** Runtime analysis, emulation, or I/O failure. */
    GNDLI_ERR_RUNTIME_ERROR = -8,
    /** Operation denied by the active analysis policy (e.g., no-decompile). */
    GNDLI_ERR_POLICY_DENIED = -9,
    /** Internal Rust panic caught at the FFI boundary or poisoned session lock. */
    GNDLI_ERR_PANIC = -99
} GndliStatus;

/** Return the compiled `gndli-ffi` ABI version (`GNDLI_ABI_VERSION`). */
uint32_t gndli_abi_version(void);

/** Return a static NUL-terminated UTF-8 library version string. Do not free. */
const char *gndli_version(void);

/**
 * Return the calling thread's last NUL-terminated UTF-8 error message, or `""`
 * if no error is set. Valid until the next FFI call on the same thread.
 * Do not free.
 */
const char *gndli_last_error(void);

/**
 * Free a heap-allocated string returned by `gndli-ffi`.
 *
 * Passing `NULL` is a no-op. Double-freeing or passing an untracked/foreign
 * pointer is a safe no-op that records a diagnostic in `gndli_last_error()`.
 */
void gndli_string_free(char *s);

/**
 * Create a new isolated analysis session and write its handle to `*out_handle`.
 *
 * `out_handle` must be non-NULL and properly aligned for `uint64_t`.
 */
int32_t gndli_session_new(uint64_t *out_handle);

/**
 * Destroy the session identified by `handle` and invalidate the handle.
 *
 * Returns `GNDLI_ERR_INVALID_HANDLE` on `0`, double-free, stale, retired, or
 * forged handles.
 */
int32_t gndli_session_free(uint64_t handle);

/**
 * Configure the SLEIGH processor specification directory for `handle`.
 *
 * `dir` must be a non-NULL, NUL-terminated UTF-8 filesystem path.
 */
int32_t gndli_session_set_sleigh_dir(uint64_t handle, const char *dir);

/**
 * Configure the compiled `.gisa` cache directory for `handle`.
 *
 * `dir` must be a non-NULL, NUL-terminated UTF-8 filesystem path.
 */
int32_t gndli_session_set_cache_dir(uint64_t handle, const char *dir);

/**
 * Load binary bytes (`data[0..len]`) into `handle` and return a JSON load
 * report in `*out_json`.
 *
 * - `data` must be non-NULL and point to `len` readable bytes (`len <= GNDLI_MAX_FFI_BYTES`).
 * - `opts_json` is optional (`NULL` uses default loader options); when non-NULL,
 *   it must be a NUL-terminated UTF-8 JSON object (e.g., `base`, `arch`, `endian`).
 * - `out_json` must be non-NULL; free the returned string with `gndli_string_free()`.
 */
int32_t gndli_load_bytes(
    uint64_t handle,
    const uint8_t *data,
    size_t len,
    const char *opts_json,
    char **out_json
);

/**
 * Load a precompiled `.gisa` ISA archive (`data[0..len]`) into `handle`.
 *
 * `data` must be non-NULL and point to `len` readable bytes (`len <= GNDLI_MAX_FFI_BYTES`).
 */
int32_t gndli_load_isa_gisa(uint64_t handle, const uint8_t *data, size_t len);

/**
 * Return JSON project metadata for `handle` in `*out_json`.
 *
 * `out_json` must be non-NULL; free with `gndli_string_free()`.
 */
int32_t gndli_project_info_json(uint64_t handle, char **out_json);

/**
 * Return a paginated JSON list of functions for `handle` in `*out_json`.
 *
 * `limit` is capped at `10000`; `limit == 0` returns an empty `items` array
 * alongside the `total` count. `out_json` must be non-NULL; free with
 * `gndli_string_free()`.
 */
int32_t gndli_list_functions_json(
    uint64_t handle,
    size_t offset,
    size_t limit,
    char **out_json
);

/**
 * Disassemble up to `count` instructions starting at `target` (function name or
 * address string such as `"0x401000"`) and write JSON to `*out_json`.
 *
 * `target` and `out_json` must be non-NULL; free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_disasm_json(
    uint64_t handle,
    const char *target,
    size_t count,
    char **out_json
);

/**
 * Assemble one or more `;`- or newline-separated instructions for `arch`
 * (`"x86_64"`, `"aarch64"`, `"arm"`, `"thumb"`, or `"riscv64"`) at virtual
 * address `addr`.
 *
 * Always writes the required encoded byte length to `*out_len`. Pass
 * `out_buf == NULL && buf_cap == 0` to probe the length without copying; if
 * `buf_cap < *out_len`, returns `GNDLI_ERR_INVALID_ARG` while preserving
 * `*out_len`. `arch`, `insn`, and `out_len` must be non-NULL and disjoint
 * from writable outputs.
 */
int32_t gndli_assemble(
    const char *arch,
    uint64_t addr,
    const char *insn,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len
);

/**
 * Decompile `target` (function name or address string) and write JSON to `*out_json`.
 *
 * - `target` must be non-NULL.
 * - `format` is optional (`NULL` defaults to `"c"`); supported values are `"c"` and `"rs"`.
 * - `out_json` must be non-NULL; free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_decompile_json(
    uint64_t handle,
    const char *target,
    const char *format,
    char **out_json
);

/**
 * Run the built-in CWE static analysis pack and write JSON findings to `*out_json`.
 *
 * `out_json` must be non-NULL; free with `gndli_string_free()`.
 */
int32_t gndli_cwe_scan_json(uint64_t handle, char **out_json);

/**
 * Execute a GNDQL query string on `handle` and write JSON results to `*out_json`.
 *
 * `query` and `out_json` must be non-NULL; free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_run_gndql_json(
    uint64_t handle,
    const char *query,
    char **out_json
);

/**
 * Transactionally create or update a symbol at `addr` named `name`, writing the
 * resulting program revision sequence number to `*out_rev`.
 *
 * `name` and `out_rev` must be non-NULL.
 */
int32_t gndli_set_symbol(
    uint64_t handle,
    uint64_t addr,
    const char *name,
    uint64_t *out_rev
);

/**
 * Run bounded emulation on `handle` and write JSON results to `*out_json`.
 *
 * - `opts_json` is optional (`NULL` uses default emulation options); when
 *   non-NULL, it must be a NUL-terminated UTF-8 JSON object.
 * - `out_json` must be non-NULL; free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_emu_run_json(
    uint64_t handle,
    const char *opts_json,
    char **out_json
);

/**
 * Callback invoked by `gndli_for_each_function` for each function in
 * deterministic `(entry, id)` order.
 *
 * Return `0` to continue iteration, or any non-zero `int32_t` to stop
 * immediately and propagate that exact status code back to the caller.
 * `name` is valid only for the duration of the callback invocation.
 */
typedef int32_t (*gndli_func_cb_t)(
    uint64_t func_id,
    uint64_t entry,
    uint64_t size,
    const char *name,
    void *user_data
);

/** Execution sandbox mode values for `gndli_session_set_sandbox_mode()` and global latch. */
typedef enum GndliSandboxMode {
    /** Standard local execution mode. */
    GNDLI_SANDBOX_STANDARD = 0,
    /** Hardened fail-closed sandbox mode (forbids JIT, host writes, symlinks). */
    GNDLI_SANDBOX_SECURE = 1
} GndliSandboxMode;

/**
 * Monotonically set the process-wide global sandbox mode (`0 = Standard`, `1 = Secure`).
 * Once latched to `Secure`, JIT activation on standalone emulator, machine, and world
 * handles returns `GNDLI_ERR_POLICY_DENIED`. Downgrades (`1 -> 0`) return `GNDLI_ERR_INVALID_ARG`.
 */
int32_t gndli_set_global_sandbox_mode(uint32_t mode);

/** Return the process-wide global sandbox mode (`GNDLI_SANDBOX_STANDARD` or `GNDLI_SANDBOX_SECURE`). */
uint32_t gndli_get_global_sandbox_mode(void);

/**
 * Monotonically set the execution sandbox mode on `handle` (both direct FFI
 * calls and its shared MCP server). Values other than `GNDLI_SANDBOX_STANDARD`
 * (`0`) or `GNDLI_SANDBOX_SECURE` (`1`) and downgrades (`1 -> 0`) return
 * `GNDLI_ERR_INVALID_ARG`.
 */
int32_t gndli_session_set_sandbox_mode(uint64_t handle, uint32_t mode);

/**
 * Monotonically enable (`forbid == 1`) or assert (`forbid == 0`) the
 * `--no-decompile` policy on `handle` (both direct FFI calls and its shared MCP
 * server). Values other than `0` or `1` and downgrades (`1 -> 0`) return
 * `GNDLI_ERR_INVALID_ARG`.
 */
int32_t gndli_session_set_no_decompile(uint64_t handle, int32_t forbid);

/**
 * Format `target` (function name or address) as `"raw"`, `"opt"`, or `"pcode"`
 * (`NULL` defaults to `"opt"`) and write JSON to `*out_json`.
 *
 * Permitted under `--no-decompile`. Free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_format_ir_json(
    uint64_t handle,
    const char *target,
    const char *mode,
    char **out_json
);

/**
 * Diff two loaded sessions (`handle_a` vs `handle_b`) using the `BSim` cascade
 * (default) or `"fast"` mode (via optional `opts_json` `{"mode":"fast|bsim"}`),
 * writing JSON to `*out_json`. Free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_diff_bsim_json(
    uint64_t handle_a,
    uint64_t handle_b,
    const char *opts_json,
    char **out_json
);

/**
 * Plan or atomically apply `v1 -> v2` knowledge migration from `old_handle`
 * into `new_handle`, writing JSON to `*out_json`.
 *
 * - `old_handle` and `new_handle` must refer to distinct sessions.
 * - `opts_json` is optional (`{"dry_run": bool, "options": { ... }}`).
 * - Free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_apply_migration_json(
    uint64_t old_handle,
    uint64_t new_handle,
    const char *opts_json,
    char **out_json
);

/**
 * Iterate over all functions in `handle` in deterministic `(entry, id)` order,
 * invoking `cb` for each entry after releasing the session lock.
 *
 * - `cb` must be non-NULL.
 * - `out_visited` is optional (`NULL` ignored); when non-NULL, receives the
 *   number of callback invocations performed before completion or early stop.
 * - Returns `0` on full completion, or the first non-zero `int32_t` returned by
 *   `cb` (or a negative `GndliStatus` code on validation/handle error).
 */
int32_t gndli_for_each_function(
    uint64_t handle,
    gndli_func_cb_t cb,
    void *user_data,
    size_t *out_visited
);

/**
 * Dispatch a single JSON-RPC 2.0 MCP v2 request on `handle` and write the JSON
 * response to `*out_json` (or `""` if the request is a JSON-RPC notification
 * requiring no reply).
 *
 * `req_json` and `out_json` must be non-NULL; free `*out_json` with `gndli_string_free()`.
 */
int32_t gndli_mcp_dispatch_json(
    uint64_t handle,
    const char *req_json,
    char **out_json
);

/* --------------------------------------------------------------------------
 * Additive standalone Emulator ABI (`gndli_emu_*`)
 * -------------------------------------------------------------------------- */

/** Memory permission bit: allow reads. */
#define GNDLI_PERM_R (1u << 0)
/** Memory permission bit: allow writes. */
#define GNDLI_PERM_W (1u << 1)
/** Memory permission bit: allow instruction fetches. */
#define GNDLI_PERM_X (1u << 2)
/** Memory permission bit: leave newly mapped pages uninitialized (for MSan). */
#define GNDLI_PERM_UNINIT (1u << 3)
/** Convenience mask: read + write. */
#define GNDLI_PERM_RW (GNDLI_PERM_R | GNDLI_PERM_W)
/** Convenience mask: read + execute. */
#define GNDLI_PERM_RX (GNDLI_PERM_R | GNDLI_PERM_X)
/** Convenience mask: read + write + execute. */
#define GNDLI_PERM_RWX (GNDLI_PERM_R | GNDLI_PERM_W | GNDLI_PERM_X)

/** Shadow/taint propagation mode values. */
#define GNDLI_TAINT_OFF 0u
#define GNDLI_TAINT_BITEXACT 1u
#define GNDLI_TAINT_LABEL_U32 2u
#define GNDLI_TAINT_CONCOLIC_SYMID 3u

/** Per-instruction code hook. Return 0 to continue, non-zero to stop. */
typedef int32_t (*gndli_code_cb_t)(uint64_t addr, uint32_t size, void *user_data);

/** Per-memory-access hook (`is_write`: 0 = read, 1 = write). Return 0 to continue. */
typedef int32_t (*gndli_mem_cb_t)(
    uint64_t addr,
    uint32_t size,
    int32_t is_write,
    void *user_data
);

/**
 * Syscall hook (`kind`: 0=Syscall, 1=Swi, 2=Svc, 3=ArmSwi, 4=Ecall).
 * Return 0 = handled (advance PC), 1 = delegate to Linux-user env,
 * 2 = exit with `*out_exit_code`, or negative = stop with hook abort.
 */
typedef int32_t (*gndli_syscall_cb_t)(
    uint64_t addr,
    uint32_t kind,
    uint64_t vector,
    int32_t *out_exit_code,
    void *user_data
);

/**
 * `CALLOTHER` user-op hook.
 * Return 0 = handled (write `*out_val` if `out_size > 0`), 1 = delegate to default,
 * or any other non-zero value = abort with HostTrap.
 */
typedef int32_t (*gndli_userop_cb_t)(
    uint64_t addr,
    const char *name,
    const uint64_t *args,
    size_t nargs,
    uint8_t out_size,
    uint64_t *out_val,
    void *user_data
);

/** Write the count of live RWX mappings in the current process (`0` expected). */
int32_t gndli_check_no_rwx(size_t *out_count);

/**
 * Create a standalone emulator from a SLEIGH directory and language ID (or alias).
 * Passing `""` for `sleigh_dir` loads from the built-in Tier-1 `gndli-specs` bundle
 * (requires the default `bundled-specs` feature); NULL is rejected.
 */
int32_t gndli_emu_new(
    const char *sleigh_dir,
    const char *cache_dir,
    const char *lang_id,
    const char *cspec,
    uint64_t *out_handle
);

/** Create a standalone emulator from a precompiled `.gisa` byte archive. */
int32_t gndli_emu_new_gisa(const uint8_t *data, size_t len, uint64_t *out_handle);

/** Destroy an emulator handle and invalidate it. */
int32_t gndli_emu_free(uint64_t handle);

/** Map guest memory `[addr, addr + size)` with `GNDLI_PERM_*` flags. */
int32_t gndli_emu_mem_map(uint64_t handle, uint64_t addr, uint64_t size, uint32_t perms);

/** Unmap guest memory `[addr, addr + size)`. */
int32_t gndli_emu_mem_unmap(uint64_t handle, uint64_t addr, uint64_t size);

/** Update permissions on mapped guest memory `[addr, addr + size)`. */
int32_t gndli_emu_mem_protect(uint64_t handle, uint64_t addr, uint64_t size, uint32_t perms);

/** Read `len` bytes from guest memory at `addr` into `out_buf`. */
int32_t gndli_emu_mem_read(uint64_t handle, uint64_t addr, uint8_t *out_buf, size_t len);

/** Write `len` bytes from `data` into guest memory at `addr`. */
int32_t gndli_emu_mem_write(uint64_t handle, uint64_t addr, const uint8_t *data, size_t len);

/** Read a named register into `*out_lo` and optional `*out_hi` (`NULL` permitted). */
int32_t gndli_emu_reg_read(
    uint64_t handle,
    const char *name,
    uint64_t *out_lo,
    uint64_t *out_hi
);

/** Write a named register from little-endian `(lo, hi)`. */
int32_t gndli_emu_reg_write(uint64_t handle, const char *name, uint64_t lo, uint64_t hi);

/** Read the guest program counter into `*out_pc`. */
int32_t gndli_emu_get_pc(uint64_t handle, uint64_t *out_pc);

/** Set the guest program counter. */
int32_t gndli_emu_set_pc(uint64_t handle, uint64_t pc);

/** Read the retired instruction count into `*out_icount`. */
int32_t gndli_emu_icount(uint64_t handle, uint64_t *out_icount);

/** Write the 32-byte BLAKE3 emulator state digest into `out_digest32`. */
int32_t gndli_emu_state_digest(uint64_t handle, uint8_t *out_digest32);

/** Enable (`1`) or disable (`0`) `gndli-jit` acceleration. */
int32_t gndli_emu_set_jit(uint64_t handle, int32_t enable);

/** Execute one instruction and return a JSON summary in `*out_json`. */
int32_t gndli_emu_step(uint64_t handle, char **out_json);

/** Execute up to `max_insns` instructions and return a JSON summary in `*out_json`. */
int32_t gndli_emu_run(uint64_t handle, uint64_t max_insns, char **out_json);

/** Return cumulative JIT statistics as JSON in `*out_json`. */
int32_t gndli_emu_jit_stats_json(uint64_t handle, char **out_json);

/** Add a guest breakpoint at `addr`. */
int32_t gndli_emu_bp_add(uint64_t handle, uint64_t addr);

/** Remove a guest breakpoint at `addr`. */
int32_t gndli_emu_bp_remove(uint64_t handle, uint64_t addr);

/** Capture a CoW emulator snapshot into `*out_snap`. */
int32_t gndli_emu_snapshot(uint64_t handle, uint64_t *out_snap);

/** Free an emulator snapshot handle. */
int32_t gndli_emu_snapshot_free(uint64_t snap);

/** Restore an emulator from snapshot handle `snap`. */
int32_t gndli_emu_restore(uint64_t handle, uint64_t snap);

/** Begin dirty-page logging (and capture CPU/shadow-stack baseline). */
int32_t gndli_emu_begin_dirty_log(uint64_t handle);

/** Stop dirty-page logging without restoring. */
int32_t gndli_emu_stop_dirty_log(uint64_t handle);

/** Restore dirty pages and CPU baseline (`keep_active`: 0 or 1; `out_pages` optional). */
int32_t gndli_emu_restore_dirty(uint64_t handle, int32_t keep_active, size_t *out_pages);

/** Install or clear (`cb == NULL`) a per-instruction code hook. */
int32_t gndli_emu_set_code_hook(uint64_t handle, gndli_code_cb_t cb, void *user_data);

/** Install or clear (`cb == NULL`) a per-memory-access hook. */
int32_t gndli_emu_set_mem_hook(uint64_t handle, gndli_mem_cb_t cb, void *user_data);

/** Install or clear (`cb == NULL`) a syscall hook. */
int32_t gndli_emu_set_syscall_hook(uint64_t handle, gndli_syscall_cb_t cb, void *user_data);

/** Install or clear (`cb == NULL`) a `CALLOTHER` user-op hook. */
int32_t gndli_emu_set_userop_hook(uint64_t handle, gndli_userop_cb_t cb, void *user_data);

/** Configure canonical Safe Mode, rootfs tarball, mock net, limits, and Lua hooks via JSON. */
int32_t gndli_emu_set_safe_mode_json(uint64_t handle, const char *opts_json);

/** Configure inline sanitizers via JSON (`msan_uninit`, `asan_heap`, `shadow_call_stack`, etc.). */
int32_t gndli_emu_set_sanitizers_json(uint64_t handle, const char *opts_json);

/** Set shadow/taint mode (`GNDLI_TAINT_*`). */
int32_t gndli_emu_set_taint_mode(uint64_t handle, uint32_t mode);

/** Apply taint `tag` to guest memory `[addr, addr + len)`. */
int32_t gndli_emu_taint_mem(uint64_t handle, uint64_t addr, size_t len, uint32_t tag);

/** Apply taint `tag` to named register `name`. */
int32_t gndli_emu_taint_reg(uint64_t handle, const char *name, uint32_t tag);

/** Read combined taint tag for guest memory `[addr, addr + len)`. */
int32_t gndli_emu_get_mem_taint(uint64_t handle, uint64_t addr, size_t len, uint32_t *out_tag);

/** Read combined taint tag for named register `name`. */
int32_t gndli_emu_get_reg_taint(uint64_t handle, const char *name, uint32_t *out_tag);

/** Load a static Linux ELF into `handle` with optional JSON (`argv`, `envp`, `stdin_hex`, `stack_size`). */
int32_t gndli_emu_load_elf(
    uint64_t handle,
    const uint8_t *data,
    size_t len,
    const char *opts_json,
    char **out_json
);

/** Return captured Linux-user `stdout`, `stderr`, and `exit_code` as JSON. */
int32_t gndli_emu_linux_stdio_json(uint64_t handle, char **out_json);

/* --------------------------------------------------------------------------
 * Additive multi-chip Machine / Chip / TTD ABI (`gndli_machine_*`)
 * -------------------------------------------------------------------------- */

/**
 * Custom MMIO peripheral callback (`is_write`: 0 = read into `*value`, 1 = write from `*value`).
 * Return 0 on success, or non-zero to raise a device fault.
 */
typedef int32_t (*gndli_mmio_cb_t)(
    uint64_t offset,
    uint32_t size,
    int32_t is_write,
    uint64_t *value,
    void *user_data
);

/** Create a new empty machine (`quantum_ps == 0` selects the default `10 us` quantum). */
int32_t gndli_machine_new(uint64_t quantum_ps, uint64_t *out_handle);

/**
 * Create a machine from a built-in reference board. Passing `""` for `sleigh_dir`
 * loads from the built-in Tier-1 `gndli-specs` bundle (requires `bundled-specs`).
 */
int32_t gndli_machine_new_board(
    const char *board,
    const char *sleigh_dir,
    const char *cache_dir,
    int32_t use_jit,
    uint64_t *out_handle
);

/** Destroy a machine handle and invalidate it. */
int32_t gndli_machine_free(uint64_t handle);

/**
 * Add a chip to `handle` (`opts_json` optional: `cache_dir`, `cspec`, `clock_hz`, `use_jit`,
 * `security`, `irq_vector`). Passing `""` for `sleigh_dir` loads from the built-in Tier-1
 * `gndli-specs` bundle (requires `bundled-specs`).
 */
int32_t gndli_machine_add_chip(
    uint64_t handle,
    uint32_t chip_id,
    const char *name,
    const char *sleigh_dir,
    const char *lang_id,
    const char *opts_json
);

/** Return registered chip IDs and optional board name as JSON. */
int32_t gndli_machine_chip_ids_json(uint64_t handle, char **out_json);

/** Map RAM `[base, base + size)` onto `chip_id` with `GNDLI_PERM_*` flags. */
int32_t gndli_machine_chip_map_ram(
    uint64_t handle,
    uint32_t chip_id,
    uint64_t base,
    uint64_t size,
    uint32_t perms
);

/** Read `len` bytes from `chip_id` RAM at `addr`. */
int32_t gndli_machine_chip_read_ram(
    uint64_t handle,
    uint32_t chip_id,
    uint64_t addr,
    uint8_t *out_buf,
    size_t len
);

/** Write `len` bytes into `chip_id` RAM at `addr`. */
int32_t gndli_machine_chip_write_ram(
    uint64_t handle,
    uint32_t chip_id,
    uint64_t addr,
    const uint8_t *data,
    size_t len
);

/** Read a named register on `chip_id` into `*out_lo` and optional `*out_hi`. */
int32_t gndli_machine_chip_reg_read(
    uint64_t handle,
    uint32_t chip_id,
    const char *name,
    uint64_t *out_lo,
    uint64_t *out_hi
);

/** Write a named register on `chip_id` from little-endian `(lo, hi)`. */
int32_t gndli_machine_chip_reg_write(
    uint64_t handle,
    uint32_t chip_id,
    const char *name,
    uint64_t lo,
    uint64_t hi
);

/** Read `chip_id`'s program counter into `*out_pc`. */
int32_t gndli_machine_chip_get_pc(uint64_t handle, uint32_t chip_id, uint64_t *out_pc);

/** Set `chip_id`'s program counter. */
int32_t gndli_machine_chip_set_pc(uint64_t handle, uint32_t chip_id, uint64_t pc);

/** Toggle JIT execution on `chip_id` (`0` or `1`). */
int32_t gndli_machine_chip_set_jit(uint64_t handle, uint32_t chip_id, int32_t enable);

/** Set or clear the halted flag on `chip_id` (`0` or `1`). */
int32_t gndli_machine_chip_set_halted(uint64_t handle, uint32_t chip_id, int32_t halted);

/** Deliver IRQ `irq` to `chip_id`. */
int32_t gndli_machine_chip_raise_irq(uint64_t handle, uint32_t chip_id, uint32_t irq);

/**
 * Attach a custom callback-backed MMIO peripheral at `[base, base + size)` on `chip_id`.
 *
 * Note: the callback adapter implements no-op `snapshot`/`restore` while leaving
 * `ttd_supported` enabled, so callers are responsible for snapshotting and restoring any
 * external host-side peripheral state alongside machine snapshots or TTD seeks.
 */
int32_t gndli_machine_chip_add_mmio(
    uint64_t handle,
    uint32_t chip_id,
    uint64_t base,
    uint64_t size,
    const char *name,
    gndli_mmio_cb_t cb,
    void *user_data
);

/** Reset a single chip (`chip_id`), leaving peer chips and the global clock intact. */
int32_t gndli_machine_chip_reset(uint64_t handle, uint32_t chip_id);

/**
 * Reset a single chip (`chip_id`) with optional JSON `CoreResetOptions` (`entry_pc`,
 * `clear_registers`, `reset_peripherals`, `flush_jit`, `reset_security`, `reset_priv_level`,
 * `init_regs`). `opts_json` may be NULL or empty for defaults.
 */
int32_t gndli_machine_chip_reset_ex(
    uint64_t handle,
    uint32_t chip_id,
    const char *opts_json
);

/** Return JSON introspection metadata for `chip_id`. */
int32_t gndli_machine_chip_info_json(uint64_t handle, uint32_t chip_id, char **out_json);

/** Step a single chip by up to `insns` instructions and return JSON summary. */
int32_t gndli_machine_chip_step(
    uint64_t handle,
    uint32_t chip_id,
    uint64_t insns,
    char **out_json
);

/** Run all chips in deterministic round-robin order for up to `max_quanta` quanta. */
int32_t gndli_machine_run_quanta(uint64_t handle, uint64_t max_quanta, char **out_json);

/** Reset the entire machine. */
int32_t gndli_machine_reset(uint64_t handle);

/** Write the 32-byte canonical BLAKE3 machine state digest into `out_digest32`. */
int32_t gndli_machine_state_digest(uint64_t handle, uint8_t *out_digest32);

/** Capture a CoW machine snapshot into `*out_snap`. */
int32_t gndli_machine_snapshot(uint64_t handle, uint64_t *out_snap);

/** Free a machine snapshot handle. */
int32_t gndli_machine_snapshot_free(uint64_t snap);

/** Restore a machine from snapshot handle `snap`. */
int32_t gndli_machine_restore(uint64_t handle, uint64_t snap);

/** Start a deterministic multi-chip TTD session anchored at `handle`'s current state. */
int32_t gndli_machine_ttd_start(
    uint64_t handle,
    uint64_t checkpoint_interval,
    uint64_t *out_ttd
);

/** Free a machine TTD session handle. */
int32_t gndli_machine_ttd_free(uint64_t ttd);

/** Record up to `max_quanta` quanta on `ttd` against `machine` and return JSON. */
int32_t gndli_machine_ttd_record(
    uint64_t ttd,
    uint64_t machine,
    uint64_t max_quanta,
    char **out_json
);

/** Seek `ttd` and `machine` to `target_ps` picoseconds and return JSON. */
int32_t gndli_machine_ttd_seek(
    uint64_t ttd,
    uint64_t machine,
    uint64_t target_ps,
    char **out_json
);

/** Return cursor and checkpoint metadata for `ttd` as JSON. */
int32_t gndli_machine_ttd_info_json(uint64_t ttd, char **out_json);

/** Load a Linux kernel image (and optional initrd) onto chip 0 of `handle`. */
int32_t gndli_machine_boot_linux(
    uint64_t handle,
    const uint8_t *image,
    size_t image_len,
    const uint8_t *initrd,
    size_t initrd_len,
    const char *opts_json,
    char **out_json
);

/** Return structured `CoreIntrospection` JSON for `chip_id` (`opts_json` optional `{"regs":[...]}`). */
int32_t gndli_machine_chip_introspect_json(
    uint64_t handle,
    uint32_t chip_id,
    const char *opts_json,
    char **out_json
);

/** Run a conservative `kmemleak` pointer scan on `chip_id` and return `KmemleakReport` JSON. */
int32_t gndli_machine_chip_scan_kmemleak_json(
    uint64_t handle,
    uint32_t chip_id,
    const char *opts_json,
    char **out_json
);

/* --------------------------------------------------------------------------
 * Additive multi-machine World ABI (`gndli_world_*`, 33 exports)
 * -------------------------------------------------------------------------- */

/** Create a new empty world (`quantum_ps == 0` selects the default `10 us` quantum). */
int32_t gndli_world_new(uint64_t quantum_ps, uint64_t *out_handle);

/**
 * Create a world from JSON or TOML `WorldSpec`. Passing `NULL` or `""` for `sleigh_dir` loads
 * Tier-1 ISAs from the built-in `gndli-specs` bundle (`cache_dir` may also be `NULL`).
 */
int32_t gndli_world_from_spec_json(
    const char *spec_str,
    const char *sleigh_dir,
    const char *cache_dir,
    uint64_t *out_handle
);

/** Destroy a world handle after synchronously draining any in-flight mutex holder. */
int32_t gndli_world_free(uint64_t handle);

/** Return serialized `WorldStatus` JSON in `*out_json`. */
int32_t gndli_world_status_json(uint64_t handle, char **out_json);

/** Start (un-stop) world scheduling. */
int32_t gndli_world_start(uint64_t handle);

/** Stop world scheduling. */
int32_t gndli_world_stop(uint64_t handle);

/** Write `1` if the world is stopped or `0` if running into `*out_stopped`. */
int32_t gndli_world_is_stopped(uint64_t handle, int32_t *out_stopped);

/** Reset the entire world and discard buffered UART TX bytes. */
int32_t gndli_world_reset(uint64_t handle);

/** Run the world for up to `max_quanta` quanta and return JSON summary. */
int32_t gndli_world_run_quanta(uint64_t handle, uint64_t max_quanta, char **out_json);

/** Step backward by `count` quanta in `handle`'s deterministic TTD timeline and return JSON. */
int32_t gndli_world_reverse_quantum_json(uint64_t handle, uint64_t count, char **out_json);

/** Step the world by `quanta` quanta (even when stopped, preserving stopped state). */
int32_t gndli_world_step_world(uint64_t handle, uint64_t quanta, char **out_json);

/** Step a single named machine in isolation by `quanta` quanta and return JSON. */
int32_t gndli_world_step_machine(
    uint64_t handle,
    const char *machine,
    uint64_t quanta,
    char **out_json
);

/** Step a single chip on `machine` in isolation by up to `insns` instructions. */
int32_t gndli_world_step_chip(
    uint64_t handle,
    const char *machine,
    uint32_t chip_id,
    uint64_t insns,
    char **out_json
);

/** Pause a named machine within the world. */
int32_t gndli_world_pause_machine(uint64_t handle, const char *machine);

/** Resume a named machine within the world. */
int32_t gndli_world_resume_machine(uint64_t handle, const char *machine);

/** Pause a named cluster on `machine`. */
int32_t gndli_world_pause_cluster(uint64_t handle, const char *machine, const char *cluster);

/** Resume a named cluster on `machine`. */
int32_t gndli_world_resume_cluster(uint64_t handle, const char *machine, const char *cluster);

/** Pause a single chip on `machine`. */
int32_t gndli_world_pause_chip(uint64_t handle, const char *machine, uint32_t chip_id);

/** Resume a single chip on `machine`. */
int32_t gndli_world_resume_chip(uint64_t handle, const char *machine, uint32_t chip_id);

/** Update the `NetLinkProfile` of `(switch_name, port)` from JSON. */
int32_t gndli_world_set_link_profile_json(
    uint64_t handle,
    const char *switch_name,
    uint32_t port,
    const char *profile_json
);

/** Push `data[0..len]` into UART RX of `(machine, chip_id)` (`out_written` optional). */
int32_t gndli_world_serial_write(
    uint64_t handle,
    const char *machine,
    uint32_t chip_id,
    const uint8_t *data,
    size_t len,
    size_t *out_written
);

/** Probe (`out_buf == NULL && buf_cap == 0`) or drain buffered UART TX (4 MiB cap). */
int32_t gndli_world_serial_drain(
    uint64_t handle,
    const char *machine,
    uint32_t chip_id,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len
);

/** Capture an atomic full-world snapshot into `*out_snap`. */
int32_t gndli_world_snapshot(uint64_t handle, uint64_t *out_snap);

/** Restore a world from full-world snapshot handle `snap`. */
int32_t gndli_world_restore(uint64_t handle, uint64_t snap);

/** Free a full-world snapshot handle. */
int32_t gndli_world_snapshot_free(uint64_t snap);

/** Probe (`out_buf == NULL && buf_cap == 0`) or serialize `snap` into `out_buf`. */
int32_t gndli_world_snapshot_to_bytes(
    uint64_t snap,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len
);

/** Deserialize a portable authenticated full-world snapshot from `data[0..len]`. */
int32_t gndli_world_snapshot_from_bytes(const uint8_t *data, size_t len, uint64_t *out_snap);

/** Capture a world-bound machine sub-snapshot into `*out_snap`. */
int32_t gndli_world_snapshot_machine(uint64_t handle, const char *machine, uint64_t *out_snap);

/** Restore `machine` from a world machine sub-snapshot handle `snap`. */
int32_t gndli_world_restore_machine(uint64_t handle, const char *machine, uint64_t snap);

/** Capture a world-bound cluster sub-snapshot into `*out_snap`. */
int32_t gndli_world_snapshot_cluster(
    uint64_t handle,
    const char *machine,
    const char *cluster,
    uint64_t *out_snap
);

/** Restore `cluster` on `machine` from a world cluster sub-snapshot handle `snap`. */
int32_t gndli_world_restore_cluster(
    uint64_t handle,
    const char *machine,
    const char *cluster,
    uint64_t snap
);

/** Capture a world-bound chip sub-snapshot into `*out_snap`. */
int32_t gndli_world_snapshot_chip(
    uint64_t handle,
    const char *machine,
    uint32_t chip_id,
    uint64_t *out_snap
);

/** Restore `chip_id` on `machine` from a world chip sub-snapshot handle `snap`. */
int32_t gndli_world_restore_chip(
    uint64_t handle,
    const char *machine,
    uint32_t chip_id,
    uint64_t snap
);

/** Free a world machine, cluster, or chip sub-snapshot handle (kind-dispatched). */
int32_t gndli_world_sub_snapshot_free(uint64_t snap);

/* --------------------------------------------------------------------------
 * Additive standalone Disassembler, Assembler & Pattern Scanner ABI
 * -------------------------------------------------------------------------- */

/** Mode bitflags for `gndli_disasm_*` and `gndli_asm_*`. */
#define GNDLI_DISASM_MODE_DEFAULT       0u
#define GNDLI_DISASM_MODE_ARM           (1u << 0)
#define GNDLI_DISASM_MODE_THUMB         (1u << 1)
#define GNDLI_DISASM_MODE_16            (1u << 2)
#define GNDLI_DISASM_MODE_32            (1u << 3)
#define GNDLI_DISASM_MODE_64            (1u << 4)
#define GNDLI_DISASM_MODE_LITTLE_ENDIAN (1u << 5)
#define GNDLI_DISASM_MODE_BIG_ENDIAN    (1u << 6)

/**
 * Create a standalone disassembler from a SLEIGH directory and language ID/alias.
 * Passing `""` for `sleigh_dir` loads from the built-in Tier-1 `gndli-specs` bundle
 * (requires `bundled-specs`); NULL is rejected.
 */
int32_t gndli_disasm_new(
    const char *sleigh_dir,
    const char *cache_dir,
    const char *arch_or_lang,
    uint32_t mode,
    uint64_t *out_handle
);

/** Create a standalone disassembler from a precompiled `.gisa` byte archive. */
int32_t gndli_disasm_new_gisa(
    const uint8_t *data,
    size_t len,
    uint32_t mode,
    uint64_t *out_handle
);

/** Destroy a standalone disassembler handle and invalidate it. */
int32_t gndli_disasm_free(uint64_t handle);

/** Update the active `GNDLI_DISASM_MODE_*` flags on a standalone disassembler handle. */
int32_t gndli_disasm_set_mode(uint64_t handle, uint32_t mode);

/** Disassemble `data[0..len]` at `addr` with optional JSON `opts_json` into `*out_json`. */
int32_t gndli_disasm_bytes_json(
    uint64_t handle,
    uint64_t addr,
    const uint8_t *data,
    size_t len,
    const char *opts_json,
    char **out_json
);

/**
 * Create a standalone two-tier assembler. NULL or `""` for `sleigh_dir` selects the
 * built-in Tier-1 encoder only (no SLEIGH backing); a directory enables the Tier-2
 * SLEIGH assembler for that language.
 */
int32_t gndli_asm_new(
    const char *sleigh_dir,
    const char *cache_dir,
    const char *arch_or_lang,
    uint32_t mode,
    uint64_t *out_handle
);

/** Create a standalone ISA-backed assembler from a precompiled `.gisa` byte archive. */
int32_t gndli_asm_new_gisa(
    const uint8_t *data,
    size_t len,
    uint32_t mode,
    uint64_t *out_handle
);

/** Destroy a standalone assembler handle and invalidate it. */
int32_t gndli_asm_free(uint64_t handle);

/** Probe (`out_buf == NULL && buf_cap == 0`) or assemble `asm_str` at `addr` into `out_buf`. */
int32_t gndli_asm_assemble(
    uint64_t handle,
    uint64_t addr,
    const char *asm_str,
    uint8_t *out_buf,
    size_t buf_cap,
    size_t *out_len,
    size_t *out_stmt_count
);

/** Scan loaded memory segments of session `handle` for IDA/YARA masked-byte `pattern`. */
int32_t gndli_pattern_scan_json(
    uint64_t handle,
    const char *pattern,
    const char *opts_json,
    char **out_json
);

/** Scan raw bytes `data[0..len]` at `base_addr` for IDA/YARA masked-byte `pattern`. */
int32_t gndli_pattern_scan_bytes_json(
    const uint8_t *data,
    size_t len,
    uint64_t base_addr,
    const char *pattern,
    const char *opts_json,
    char **out_json
);

#ifdef __cplusplus
}
#endif

#endif /* GONDELI_H */
