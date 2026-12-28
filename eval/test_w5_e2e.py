#!/usr/bin/env python3
"""Clean-room Wave 5 E2E and adversarial audit suite for Gondeli v2.

Validates all four Layer 5 crates against strict boundary invariants:
  1. `gndli-web` (`wasm32-unknown-unknown --release`): zero imports, live Node.js
     (V8) + Wasmtime (multi-memory WAT shim) execution, real ELF + `.gisa`,
     CWE-134 `F1`, 100-call zero-growth leak check, adversarial ABI inputs, and
     static CDN/XSS audit of `crates/gndli-web/web/`.
  2. `gndli-agent` (MCP v2 via `gndli mcp`): JSON-RPC 2.0 protocol/errors,
     `> 8 MiB` line rejection, blank-line survival, strict `max_bytes` budgets,
     `batch_mutate` atomicity, anti-gaming (no C-file-write tool, `void *` deref
     rejection + rename/TypeId bypass blocks + opaque acceptance, `param_index`
     cap, `/dev/zero` rejection, `@include` & `max_insns` caps), and full RE E2E.
  3. `gndli-cli`: all subcommands, exit codes, and zero stray child processes.
  4. Collab WS relay (`gndli collab`): raw-socket RFC 6455 handshake, 2-client
     sync/broadcast, conflict, ping/pong, fragmentation, unmasked/RSV `1002`,
     `> 4 MiB` `1009`, `max_clients` `503`, `> 16 KiB` HTTP header rejection.
  5. Web HTTP server (`gndli web`): `GET`/`HEAD`, `.wasm` MIME + nosniff/COOP/
     COEP headers, path traversal, percent-encoding, NULs, `POST` `405`,
     escaping symlink, and oversized header rejection.
  6. `gndli-ffi`: 1:1 `nm -D` vs `include/gondeli.h` symbol parity, strict C11
     `-Wall -Wextra -Werror -pedantic` (+ ASan/UBSan when available), NULL/handle/
     UAF/double-free/ABA/wrong-tag/alignment/overlap/UTF-8/size/8x50-pthread
     torture, and real `.gisa` + ELF roundtrip.

SLEIGH specs are resolved strictly from `--sleigh-dir` or `$GONDELI_SLEIGH_DIR`
(fail-closed; zero implicit sibling-directory fallbacks).
"""

from __future__ import annotations

import argparse, base64, gzip, hashlib, json, os, re, shutil, socket, struct
import subprocess, sys, tempfile, time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
# Minimal RISC-V64 bare-metal image printing "HELLO RV64\n" to UART16550 (0x1000_0000), then EBREAK.
RV64_HELLO_HEX = (
    "b70200101703000013034302834303006388030023807200130313006ff01fff"
    "730010006ff0dfff48454c4c4f20525636340a00"
)
# Minimal Cortex-M vector table hint (SP=0x2000_4000, Thumb reset=0x0800_0101).
CORTEX_M_HINT_HEX = (
    "0040002001010008090100080901000809010008090100080901000800000000"
    "0000000000000000000000000901000809010008000000000901000809010008" + "00bf" * 64
)
TOY_SPEC_MODEL: dict[str, Any] = {
    "name": "toy_w5", "version": 1, "endian": "Little", "alignment": 2,
    "spaces": [
        {"name": "ram", "kind": "Ram", "size": 4, "wordsize": 1, "is_default": True},
        {"name": "register", "kind": "Register", "size": 4, "wordsize": 1, "is_default": False},
    ],
    "register_groups": [{"offset": 0, "size": 4, "names": ["r0", "r1", "pc"]}],
    "context": None,
    "tokens": [{"name": "instr", "bits": 16, "endian": None, "fields": [
        {"name": "op", "low_bit": 0, "high_bit": 7, "signed": False, "hex": True},
        {"name": "imm", "low_bit": 8, "high_bit": 15, "signed": False, "hex": True},
    ]}],
    "attach_variables": [], "attach_values": [], "attach_names": [], "user_ops": [],
    "constructors": [
        {"table": None, "display": "nop", "pattern": "op=0x00", "actions": None, "body": ""},
        {"table": None, "display": "movi r0, imm", "pattern": "op=0x01 & imm", "actions": None, "body": "r0 = imm;"},
        {"table": None, "display": "addi r0, imm", "pattern": "op=0x02 & imm", "actions": None, "body": "r0 = r0 + imm;"},
    ],
    "extra_lines": [],
}

NODE_WASM_JS = r"""'use strict';
const fs = require('fs');
const [wp, gp, e1, e17] = process.argv.slice(2);
const out = [], te = new TextEncoder(), td = new TextDecoder('utf-8', { fatal: false });
const chk = (n, ok, d = '') => out.push({ name: n, ok: Boolean(ok), detail: String(d).slice(0, 200) });
const wb = fs.readFileSync(wp);
chk('wasm_validate', WebAssembly.validate(wb), `bytes=${wb.length}`);
const mod = new WebAssembly.Module(wb), imps = WebAssembly.Module.imports(mod);
chk('zero_imports', imps.length === 0, JSON.stringify(imps));
const exps = WebAssembly.Module.exports(mod).map((e) => `${e.name}:${e.kind}`);
const req = ['memory:memory','gndli_alloc:function','gndli_dealloc:function','gndli_web_init:function',
  'gndli_web_dispatch:function','gndli_web_load_binary:function','gndli_web_load_isa:function','gndli_web_version:function'];
chk('required_exports', req.every((r) => exps.includes(r)), exps.join(','));
chk('export_count_ge_8', exps.length >= 8, `count=${exps.length}`);
function mk() {
  const ex = new WebAssembly.Instance(mod, {}).exports;
  const take = (pk) => {
    const p = BigInt.asUintN(64, pk); if (p === 0n) return null;
    const ptr = Number(p & 0xffffffffn) >>> 0, len = Number((p >> 32n) & 0xffffffffn) >>> 0;
    const cp = new Uint8Array(ex.memory.buffer).slice(ptr, ptr + len); ex.gndli_dealloc(ptr, len); return cp;
  };
  const send = (b, fn = ex.gndli_web_dispatch) => {
    const p = ex.gndli_alloc(b.length) >>> 0;
    if (b.length > 0 && p === 0) throw new Error(`alloc(${b.length})=0`);
    if (b.length > 0) new Uint8Array(ex.memory.buffer).set(b, p);
    try { return take(fn(p, b.length)); } finally { if (p) ex.gndli_dealloc(p, b.length); }
  };
  const rpc = (op, params = {}) => { const r = send(te.encode(JSON.stringify({ op, params }))); return r ? JSON.parse(td.decode(r)) : null; };
  return { ex, take, send, rpc };
}
const gisa = fs.readFileSync(gp), elf01 = fs.readFileSync(e1), elf17 = fs.readFileSync(e17);
{
  const { ex, take, send, rpc } = mk();
  chk('before_init_info', rpc('info')?.ok === true);
  chk('init', ex.gndli_web_init() === 1);
  const ver = take(ex.gndli_web_version()); chk('version', ver && ver.length > 0, ver ? td.decode(ver) : 'null');
  chk('load_isa', JSON.parse(td.decode(send(gisa, ex.gndli_web_load_isa))).ok === true);
  chk('load_elf01', JSON.parse(td.decode(send(elf01, ex.gndli_web_load_binary))).ok === true);
  const rev0 = rpc('info')?.data?.revision; chk('info', typeof rev0 === 'number', `rev=${rev0}`);
  const fns = rpc('list_functions')?.data?.items || []; chk('list_functions', fns.length > 0, `n=${fns.length}`);
  const mf = fns.find((f) => f.name === 'main') || fns[0];
  chk('disasm', rpc('disasm', { func: mf.name, count: 16 })?.data?.count > 0);
  chk('mid_ir', rpc('mid_ir', { func: mf.name })?.data?.block_count > 0);
  const dc = rpc('decompile', { func: mf.name, format: 'c' });
  chk('decompile_c', Boolean(dc?.ok && dc.data.code.length > 0 && dc.data.source_map.length > 0));
  const dr = rpc('decompile', { func: mf.name, format: 'rs' });
  chk('decompile_rs', Boolean(dr?.ok && dr.data.code.length > 0 && dr.data.source_map.length > 0));
  chk('run_gndql', (rpc('run_gndql', { query: 'select A, N from function(A, N, _, _).' })?.data?.row_count || 0) > 0);
  const cm = rpc('set_comment', { addr: mf.addr, text: 'w5-audit' });
  const rev1 = rpc('info')?.data?.revision; chk('set_comment_rev', Boolean(cm?.ok && rev1 === rev0 + 1), `${rev0}->${rev1}`);
  chk('load_elf17', JSON.parse(td.decode(send(elf17, ex.gndli_web_load_binary))).ok === true);
  const cw = rpc('cwe_scan')?.data?.findings || [];
  chk('cwe_scan_f1', cw.some((f) => String(f.cwe).includes('134') && f.fidelity === 'F1'));
  for (let i = 0; i < 5; i++) rpc('info');
  const pb = ex.memory.buffer.byteLength / 65536;
  for (let i = 0; i < 100; i++) { if (!rpc('info')?.ok) throw new Error(`iter ${i}`); rpc('disasm', { func: mf.name, count: 8 }); }
  const pa = ex.memory.buffer.byteLength / 65536; chk('loop_100_no_leak', pa === pb, `${pb}->${pa}`);
  chk('gndql_blowup', rpc('run_gndql', { query: 'n(X) :- symbol(X,_,_). b(A,B,C,D) :- n(A),n(B),n(C),n(D). select A from b(A,B,C,D).' })?.ok === false);
  chk('gndql_unstrat', rpc('run_gndql', { query: 'p(X) :- symbol(X,_,_), not p(X). select X from p(X).' })?.ok === false);
}
const adv = (n, fn) => { try { const c = mk(); c.ex.gndli_web_init(); chk(n, fn(c) !== false); } catch (e) { chk(n, false, `TRAP:${e}`); } };
adv('adv_alloc_0', ({ ex }) => (ex.gndli_alloc(0) >>> 0) === 0);
adv('adv_alloc_u32max', ({ ex }) => (ex.gndli_alloc(0xffffffff) >>> 0) === 0);
adv('adv_alloc_over_128m', ({ ex }) => (ex.gndli_alloc(128 * 1024 * 1024 + 1) >>> 0) === 0);
adv('adv_dealloc_bad', ({ ex }) => {
  const p = ex.gndli_alloc(32) >>> 0;
  ex.gndli_dealloc(0, 0); ex.gndli_dealloc(0, 16); ex.gndli_dealloc(0x100, 16);
  ex.gndli_dealloc(p, 16); ex.gndli_dealloc(p + 1, 31); ex.gndli_dealloc(p, 32); ex.gndli_dealloc(p, 32);
});
adv('adv_dispatch_null', ({ ex, take }) => take(ex.gndli_web_dispatch(0, 10)) === null);
adv('adv_dispatch_128m', ({ ex, take }) => { const p = ex.gndli_alloc(16) >>> 0; const r = take(ex.gndli_web_dispatch(p, 128 * 1024 * 1024)); ex.gndli_dealloc(p, 16); return r === null; });
adv('adv_dispatch_1oob', ({ ex, take }) => { const b = te.encode('{"op":"info"}'); const p = ex.gndli_alloc(b.length) >>> 0; new Uint8Array(ex.memory.buffer).set(b, p); const r = take(ex.gndli_web_dispatch(p, b.length + 1)); ex.gndli_dealloc(p, b.length); return r === null; });
adv('adv_dispatch_wrap', ({ ex, take }) => take(ex.gndli_web_dispatch(0xfffffff0, 0x20)) === null);
adv('adv_bad_json', ({ send }) => JSON.parse(td.decode(send(te.encode('{bad')))).ok === false);
adv('adv_nested_json', ({ send }) => JSON.parse(td.decode(send(te.encode('{"op":"info","params":' + '{"a":'.repeat(500) + '1' + '}'.repeat(500) + '}')))).ok === false);
adv('adv_bad_utf8', ({ send }) => JSON.parse(td.decode(send(new Uint8Array([0xff, 0xfe, 0x80])))).ok === false);
adv('adv_trunc_elf', ({ ex, send }) => JSON.parse(td.decode(send(elf01.slice(0, 24), ex.gndli_web_load_binary))).ok === false);
adv('adv_bad_gisa', ({ ex, send }) => JSON.parse(td.decode(send(new Uint8Array([1, 2, 3, 4]), ex.gndli_web_load_isa))).ok === false);
adv('adv_slaspec_inc', ({ rpc }) => rpc('load_isa_slaspec', { slaspec: '@include "/etc/passwd"\n' })?.ok === false);
console.log(JSON.stringify(out));"""

WASMTIME_WAT = r"""(module
  (import "gndli" "memory" (memory $gm 1))
  (import "gndli" "gndli_alloc" (func $ga (param i32) (result i32)))
  (import "gndli" "gndli_dealloc" (func $gd (param i32 i32)))
  (import "gndli" "gndli_web_init" (func $gi (result i32)))
  (import "gndli" "gndli_web_dispatch" (func $gp (param i32 i32) (result i64)))
  (import "gndli" "gndli_web_load_binary" (func $gb (param i32 i32) (result i64)))
  (import "gndli" "gndli_web_load_isa" (func $gs (param i32 i32) (result i64)))
  (import "wasi_snapshot_preview1" "fd_read" (func $fr (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_write" (func $fw (param i32 i32 i32 i32) (result i32)))
  (memory $dm 32) (export "memory" (memory $dm))
  (func $grow (param $need i32) (local $cur i32)
    (local.set $cur (i32.mul (memory.size $dm) (i32.const 65536)))
    (if (i32.gt_u (local.get $need) (local.get $cur)) (then
      (if (i32.eq (memory.grow $dm (i32.div_u (i32.add (i32.sub (local.get $need) (local.get $cur)) (i32.const 65535)) (i32.const 65536))) (i32.const -1)) (then (unreachable))))))
  (func $rx (param $dst i32) (param $n i32) (result i32) (local $g i32) (local $r i32)
    (call $grow (i32.add (local.get $dst) (local.get $n)))
    (block $d (loop $l (br_if $d (i32.ge_u (local.get $g) (local.get $n)))
      (i32.store $dm (i32.const 0) (i32.add (local.get $dst) (local.get $g))) (i32.store $dm (i32.const 4) (i32.sub (local.get $n) (local.get $g)))
      (if (call $fr (i32.const 0) (i32.const 0) (i32.const 1) (i32.const 8)) (then (return (i32.const 0))))
      (local.set $r (i32.load $dm (i32.const 8))) (if (i32.eqz (local.get $r)) (then (return (i32.const 0))))
      (local.set $g (i32.add (local.get $g) (local.get $r))) (br $l))) (i32.const 1))
  (func $wx (param $src i32) (param $n i32) (local $s i32) (local $w i32)
    (block $d (loop $l (br_if $d (i32.ge_u (local.get $s) (local.get $n)))
      (i32.store $dm (i32.const 16) (i32.add (local.get $src) (local.get $s))) (i32.store $dm (i32.const 20) (i32.sub (local.get $n) (local.get $s)))
      (if (call $fw (i32.const 1) (i32.const 16) (i32.const 1) (i32.const 24)) (then (unreachable)))
      (local.set $w (i32.load $dm (i32.const 24))) (if (i32.eqz (local.get $w)) (then (unreachable)))
      (local.set $s (i32.add (local.get $s) (local.get $w))) (br $l))))
  (func $hdr (param $st i32) (param $ln i32)
    (i32.store $dm (i32.const 32) (local.get $st)) (i32.store $dm (i32.const 36) (local.get $ln)) (call $wx (i32.const 32) (i32.const 8)))
  (func $emit (param $pk i64) (local $p i32) (local $n i32)
    (if (i64.eqz (local.get $pk)) (then (call $hdr (i32.const 1) (i32.const 0)) (return)))
    (local.set $p (i32.wrap_i64 (local.get $pk))) (local.set $n (i32.wrap_i64 (i64.shr_u (local.get $pk) (i64.const 32))))
    (call $grow (i32.add (i32.const 0x100) (local.get $n))) (memory.copy $dm $gm (i32.const 0x100) (local.get $p) (local.get $n))
    (call $gd (local.get $p) (local.get $n)) (call $hdr (i32.const 0) (local.get $n)) (call $wx (i32.const 0x100) (local.get $n)))
  (func $cin (param $n i32) (result i32) (local $p i32)
    (if (i32.eqz (local.get $n)) (then (return (i32.const 0))))
    (local.set $p (call $ga (local.get $n))) (if (i32.eqz (local.get $p)) (then (unreachable)))
    (memory.copy $gm $dm (local.get $p) (i32.const 0x100) (local.get $n)) (local.get $p))
  (func (export "_start") (local $op i32) (local $ln i32) (local $p i32) (local $pk i64)
    (block $eof (loop $l
      (br_if $eof (i32.eqz (call $rx (i32.const 40) (i32.const 8))))
      (local.set $op (i32.load $dm (i32.const 40))) (local.set $ln (i32.load $dm (i32.const 44)))
      (if (i32.and (i32.ne (local.get $op) (i32.const 5)) (i32.gt_u (local.get $ln) (i32.const 0)))
        (then (br_if $eof (i32.eqz (call $rx (i32.const 0x100) (local.get $ln))))))
      (if (i32.eq (local.get $op) (i32.const 1)) (then (i32.store $dm (i32.const 48) (call $gi)) (call $hdr (i32.const 0) (i32.const 4)) (call $wx (i32.const 48) (i32.const 4)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 2)) (then (local.set $p (call $cin (local.get $ln))) (local.set $pk (call $gs (local.get $p) (local.get $ln))) (if (local.get $p) (then (call $gd (local.get $p) (local.get $ln)))) (call $emit (local.get $pk)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 3)) (then (local.set $p (call $cin (local.get $ln))) (local.set $pk (call $gb (local.get $p) (local.get $ln))) (if (local.get $p) (then (call $gd (local.get $p) (local.get $ln)))) (call $emit (local.get $pk)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 4)) (then (local.set $p (call $cin (local.get $ln))) (local.set $pk (call $gp (local.get $p) (local.get $ln))) (if (local.get $p) (then (call $gd (local.get $p) (local.get $ln)))) (call $emit (local.get $pk)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 5)) (then (i32.store $dm (i32.const 48) (call $ga (local.get $ln))) (call $hdr (i32.const 0) (i32.const 4)) (call $wx (i32.const 48) (i32.const 4)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 6)) (then (i64.store $dm (i32.const 48) (call $gp (i32.load $dm (i32.const 0x100)) (i32.load $dm (i32.const 0x104)))) (call $hdr (i32.const 0) (i32.const 8)) (call $wx (i32.const 48) (i32.const 8)) (br $l)))
      (if (i32.eq (local.get $op) (i32.const 8)) (then (i32.store $dm (i32.const 48) (memory.size $gm)) (call $hdr (i32.const 0) (i32.const 4)) (call $wx (i32.const 48) (i32.const 4)) (br $l)))
      (unreachable)))))"""

FFI_DRIVER_C = r"""#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gondeli.h"
static int g_pass = 0, g_fail = 0;
#define C(n, c, d) do { if (c) g_pass++; else { g_fail++; fprintf(stderr, "FFI_FAIL[%s]:%s\n", n, (d)?(d):""); } } while (0)
static uint8_t *slurp(const char *p, size_t *n) {
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    if (sz < 0) { fclose(f); return NULL; }
    uint8_t *b = (uint8_t *)malloc((size_t)sz + 1); if (!b) { fclose(f); return NULL; }
    size_t g = fread(b, 1, (size_t)sz, f); fclose(f);
    if (g != (size_t)sz) { free(b); return NULL; }
    b[sz] = 0; *n = (size_t)sz; return b;
}
static void *worker(void *arg) {
    int *errs = (int *)arg;
    for (int i = 0; i < 50; i++) {
        uint64_t h = 0; char *s = NULL;
        if (gndli_session_new(&h) != GNDLI_OK || !h) { (*errs)++; continue; }
        int rc = gndli_project_info_json(h, &s);
        if (rc == GNDLI_OK && s) { gndli_string_free(s); gndli_string_free(s); } else if (s) (*errs)++;
        if (gndli_session_free(UINT64_MAX) != GNDLI_ERR_INVALID_HANDLE) (*errs)++;
        const char *e = gndli_last_error(); if (!e || !e[0]) (*errs)++;
        if (gndli_session_free(h) != GNDLI_OK) (*errs)++;
        if (gndli_session_free(h) != GNDLI_ERR_INVALID_HANDLE) (*errs)++;
    }
    return NULL;
}
int main(int argc, char **argv) {
    const char *ver = gndli_version();
    C("abi", gndli_abi_version() == GNDLI_ABI_VERSION, "");
    C("ver", ver && ver[0], "");
    C("new_null", gndli_session_new(NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("free_0", gndli_session_free(0) == GNDLI_ERR_INVALID_HANDLE, "");
    C("free_max", gndli_session_free(UINT64_MAX) == GNDLI_ERR_INVALID_HANDLE, "");
    char stk[16] = "forged", *out = stk, *ov = NULL;
    gndli_string_free(NULL); gndli_string_free(stk); gndli_string_free((char *)(uintptr_t)ver);
    C("forged_str", gndli_last_error()[0] != '\0', "");
    uint64_t h = 0, rev = 0;
    C("new_ok", gndli_session_new(&h) == GNDLI_OK && h, gndli_last_error());
    uint64_t bt = h ^ (0x5ULL << 60);
    C("bad_tag", gndli_session_free(bt) == GNDLI_ERR_INVALID_HANDLE, "");
    C("bad_tag_info", gndli_project_info_json(bt, &out) == GNDLI_ERR_INVALID_HANDLE && !out, "");
    C("zero_gen", gndli_session_free(1ULL << 60) == GNDLI_ERR_INVALID_HANDLE, "");
    C("overlap", gndli_load_bytes(h, (const uint8_t *)(void *)&ov, sizeof(ov), NULL, &ov) == GNDLI_ERR_INVALID_ARG, "");
    uint8_t d[8] = {0x7f,'E','L','F',2,1,1,0};
    C("n_sl", gndli_session_set_sleigh_dir(h, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_ca", gndli_session_set_cache_dir(h, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_ld", gndli_load_bytes(h, NULL, 8, NULL, &out) == GNDLI_ERR_NULL_POINTER, "");
    C("n_lo", gndli_load_bytes(h, d, 8, NULL, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("sz_max", gndli_load_bytes(h, d, SIZE_MAX, NULL, &out) == GNDLI_ERR_TOO_LARGE, "");
    C("sz_300m", gndli_load_bytes(h, d, (size_t)300u*1024u*1024u, NULL, &out) == GNDLI_ERR_TOO_LARGE, "");
    C("n_isa", gndli_load_isa_gisa(h, NULL, 8) == GNDLI_ERR_NULL_POINTER, "");
    C("sz_isa", gndli_load_isa_gisa(h, d, SIZE_MAX) == GNDLI_ERR_TOO_LARGE, "");
    C("n_info", gndli_project_info_json(h, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_fn", gndli_list_functions_json(h, 0, 10, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_dis", gndli_disasm_json(h, NULL, 4, &out) == GNDLI_ERR_NULL_POINTER && gndli_disasm_json(h, "m", 4, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_dec", gndli_decompile_json(h, NULL, "c", &out) == GNDLI_ERR_NULL_POINTER && gndli_decompile_json(h, "m", "c", NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_cwe", gndli_cwe_scan_json(h, NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_gq", gndli_run_gndql_json(h, NULL, &out) == GNDLI_ERR_NULL_POINTER && gndli_run_gndql_json(h, "x", NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_sym", gndli_set_symbol(h, 0x1000, NULL, &rev) == GNDLI_ERR_NULL_POINTER && gndli_set_symbol(h, 0x1000, "x", NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_emu", gndli_emu_run_json(h, "{}", NULL) == GNDLI_ERR_NULL_POINTER, "");
    C("n_mcp", gndli_mcp_dispatch_json(h, NULL, &out) == GNDLI_ERR_NULL_POINTER && gndli_mcp_dispatch_json(h, "{}", NULL) == GNDLI_ERR_NULL_POINTER, "");
    const char bu[3] = {(char)0xff, (char)0xfe, 0};
    C("utf8", gndli_session_set_sleigh_dir(h, bu) == GNDLI_ERR_INVALID_UTF8 && gndli_disasm_json(h, bu, 4, &out) == GNDLI_ERR_INVALID_UTF8 && gndli_mcp_dispatch_json(h, bu, &out) == GNDLI_ERR_INVALID_UTF8 && gndli_set_symbol(h, 0x1000, bu, &rev) == GNDLI_ERR_INVALID_UTF8, "");
    if (argc > 2) {
        size_t gl = 0, el = 0; uint8_t *gb = slurp(argv[1], &gl), *eb = slurp(argv[2], &el);
        C("slurp", gb && eb, "");
        if (gb && eb) {
            C("isa", gndli_load_isa_gisa(h, gb, gl) == GNDLI_OK, gndli_last_error());
            C("elf", gndli_load_bytes(h, eb, el, NULL, &out) == GNDLI_OK && out, gndli_last_error());
            if (out && out[0]) gndli_string_free(out + 1);
            gndli_string_free(out); out = NULL;
            C("info", gndli_project_info_json(h, &out) == GNDLI_OK && out, gndli_last_error()); gndli_string_free(out); out = NULL;
            C("fns", gndli_list_functions_json(h, 0, 50, &out) == GNDLI_OK && out && strstr(out, "main"), gndli_last_error()); gndli_string_free(out); out = NULL;
            C("dis", gndli_disasm_json(h, "main", 8, &out) == GNDLI_OK && out, gndli_last_error()); gndli_string_free(out); out = NULL;
            C("dec", gndli_decompile_json(h, "main", "c", &out) == GNDLI_OK && out, gndli_last_error()); gndli_string_free(out); out = NULL;
            C("cwe", gndli_cwe_scan_json(h, &out) == GNDLI_OK && out && strstr(out, "134"), gndli_last_error()); gndli_string_free(out); out = NULL;
            C("gq", gndli_run_gndql_json(h, "select A, N from function(A, N, _, _).", &out) == GNDLI_OK && out && strstr(out, "main"), gndli_last_error()); gndli_string_free(out); out = NULL;
            C("sym", gndli_set_symbol(h, 0x1050, "ffi_main", &rev) == GNDLI_OK && rev > 0, gndli_last_error());
            C("mcp", gndli_mcp_dispatch_json(h, "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}", &out) == GNDLI_OK && out && strstr(out, "\"result\""), gndli_last_error());
            gndli_string_free(out); gndli_string_free(out); out = NULL;
        }
        free(gb); free(eb);
    }
    C("free_ok", gndli_session_free(h) == GNDLI_OK, gndli_last_error());
    C("dfree", gndli_session_free(h) == GNDLI_ERR_INVALID_HANDLE, "");
    C("uaf", gndli_project_info_json(h, &out) == GNDLI_ERR_INVALID_HANDLE, "");
    uint64_t h2 = 0; C("aba", gndli_session_new(&h2) == GNDLI_OK && h2 != h, "");
    C("uaf_aba", gndli_project_info_json(h, &out) == GNDLI_ERR_INVALID_HANDLE, "");
    C("free_h2", gndli_session_free(h2) == GNDLI_OK, "");
    pthread_t th[8]; int errs[8] = {0}, te = 0;
    for (int i = 0; i < 8; i++) pthread_create(&th[i], NULL, worker, &errs[i]);
    for (int i = 0; i < 8; i++) { pthread_join(th[i], NULL); te += errs[i]; }
    C("pthreads_8x50", te == 0, "errs");
    printf("{\"pass\":%d,\"fail\":%d}\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}"""


@dataclass
class CheckResult:
    suite: str
    name: str
    ok: bool
    detail: str = ""


class Suite:
    def __init__(self) -> None:
        self.results: list[CheckResult] = []

    def chk(self, suite: str, name: str, ok: bool, detail: str = "") -> None:
        self.results.append(CheckResult(suite, name, bool(ok), str(detail)[:240]))

    def summary(self) -> dict[str, Any]:
        failed = [asdict(r) for r in self.results if not r.ok]
        return {"total": len(self.results), "pass": len(self.results) - len(failed), "fail": len(failed), "failures": failed}


def resolve_sleigh_dir(explicit: Path | None) -> Path:
    raw = str(explicit) if explicit is not None else os.environ.get("GONDELI_SLEIGH_DIR", "").strip()
    if not raw:
        print("error: set GONDELI_SLEIGH_DIR or pass --sleigh-dir", file=sys.stderr)
        raise SystemExit(2)
    p = Path(raw).resolve()
    if not p.is_dir():
        print(f"error: SLEIGH directory does not exist: {p}", file=sys.stderr)
        raise SystemExit(2)
    return p


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None, timeout: float = 180.0, stdin_data: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, env=env, input=stdin_data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def stop_proc(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def ensure_builds(repo: Path, target_dir: Path, selected: set[str], args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
    m = str(repo / "Cargo.toml")
    if not args.skip_build:
        cmds: list[list[str]] = []
        if selected & {"web", "http"}:
            cmds.append(["cargo", "build", "--manifest-path", m, "-p", "gndli-web", "--target", "wasm32-unknown-unknown", "--release", "--offline"])
        has_cached_x86 = bool(args.cache_dir and list(args.cache_dir.glob("*x86*.gisa")))
        if selected & {"mcp", "cli", "ws", "http"} or (selected & {"web", "ffi"} and not has_cached_x86):
            cmds.append(["cargo", "build", "--manifest-path", m, "-p", "gndli-cli", "--release", "--offline"])
        if "ffi" in selected:
            cmds.append(["cargo", "build", "--manifest-path", m, "-p", "gndli-ffi", "--release", "--offline"])
            cmds.append(["cargo", "build", "--manifest-path", m, "-p", "gndli-ffi", "--offline"])
        for cmd in cmds:
            r = run_cmd(cmd, env=env, timeout=300.0)
            if r.returncode != 0:
                raise RuntimeError(f"build failed ({' '.join(cmd)}):\n{r.stderr.decode('utf-8', 'replace')[-1500:]}")
    return (
        Path(args.gndli_bin) if args.gndli_bin else target_dir / "release" / "gndli",
        Path(args.wasm) if args.wasm else target_dir / "wasm32-unknown-unknown" / "release" / "gndli_web.wasm",
        Path(args.ffi_lib) if args.ffi_lib else target_dir / "release" / "libgndli_ffi.so",
        target_dir / "debug" / "libgndli_ffi.so",
    )


def ensure_x86_gisa(gndli: Path, elf01: Path, sleigh_dir: Path, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for name in ("x86_LE_64_default__gcc.gisa", "x86_LE_64_default.gisa", "x86_64.gisa"):
        cand = cache_dir / name
        if cand.is_file() and cand.stat().st_size > 1024:
            return cand
    r = run_cmd([str(gndli), "disasm", str(elf01), "--func", "main", "--count", "4", "--sleigh-dir", str(sleigh_dir), "--cache", str(cache_dir)], timeout=120.0)
    if r.returncode != 0:
        raise RuntimeError(f"failed to populate x86_64 .gisa cache: {r.stderr.decode('utf-8', 'replace')[:400]}")
    for cand in sorted(cache_dir.glob("*.gisa")):
        if "x86" in cand.name.lower():
            return cand
    raise RuntimeError(f"no x86 .gisa found in {cache_dir}")


def test_web(s: Suite, repo: Path, wasm: Path, gisa: Path, elf01: Path, elf17: Path, tmp: Path) -> None:
    s.chk("web", "wasm_exists", wasm.is_file(), str(wasm))
    if not wasm.is_file():
        return
    web_dir = repo / "crates" / "gndli-web" / "web"
    bad_pat = re.compile(r"https?://|innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\s*\(|new\s+Function|javascript:|\bon[a-z]+\s*=", re.I)
    asset_files = [web_dir / "index.html", *sorted(web_dir.glob("*.css"))]
    asset_files.extend(sorted(web_dir.glob("*.js")))
    if (web_dir / "src").is_dir():
        asset_files.extend(sorted((web_dir / "src").glob("*.ts")))
    hits = [
        f"{p.relative_to(web_dir)}:{m.group(0)}"
        for p in asset_files
        if p.is_file()
        for m in bad_pat.finditer(p.read_text(encoding="utf-8"))
    ]
    s.chk("web", "assets_no_cdn_xss", not hits, ", ".join(hits[:8]))

    node = shutil.which("node")
    s.chk("web", "node_available", node is not None)
    if node:
        for js_path in sorted(web_dir.glob("*.js")):
            syn = run_cmd([node, "--input-type=module", "--check"], stdin_data=js_path.read_bytes(), timeout=15.0)
            s.chk("web", f"{js_path.stem}_js_syntax", syn.returncode == 0, syn.stderr.decode("utf-8", "replace"))
        jp = tmp / "web_node.cjs"
        jp.write_text(NODE_WASM_JS, encoding="utf-8")
        nr = run_cmd([node, str(jp), str(wasm), str(gisa), str(elf01), str(elf17)], timeout=60.0)
        if nr.returncode != 0:
            s.chk("web", "node_run", False, nr.stderr.decode("utf-8", "replace")[:260])
        else:
            for item in json.loads(nr.stdout.decode("utf-8")):
                s.chk("web", f"node_{item['name']}", item["ok"], item.get("detail", ""))

    wt = shutil.which("wasmtime")
    s.chk("web", "wasmtime_available", wt is not None)
    if wt:
        wp = tmp / "wt_drv.wat"
        wp.write_text(WASMTIME_WAT, encoding="utf-8")
        proc = subprocess.Popen([wt, "run", "--preload", f"gndli={wasm}", str(wp)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin and proc.stdout and proc.stderr
        def rx(n: int) -> bytes:
            b = bytearray()
            while len(b) < n:
                c = proc.stdout.read(n - len(b))
                if not c:
                    raise RuntimeError(proc.stderr.read().decode("utf-8", "replace")[:200])
                b.extend(c)
            return bytes(b)
        def call(op: int, arg: int | bytes = b"") -> tuple[int, bytes]:
            proc.stdin.write(struct.pack("<II", op, arg & 0xFFFFFFFF) if isinstance(arg, int) else struct.pack("<II", op, len(arg)) + arg)
            proc.stdin.flush()
            st, ln = struct.unpack("<II", rx(8))
            return st, rx(ln) if ln else b""
        def rpc(op: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
            st, d = call(4, json.dumps({"op": op, "params": params or {}}).encode())
            return None if st == 1 else json.loads(d)
        try:
            s.chk("web", "wt_init", struct.unpack("<I", call(1)[1])[0] == 1)
            s.chk("web", "wt_load_isa", json.loads(call(2, gisa.read_bytes())[1]).get("ok") is True)
            s.chk("web", "wt_load_elf01", json.loads(call(3, elf01.read_bytes())[1]).get("ok") is True)
            rev0 = (rpc("info") or {}).get("data", {}).get("revision")
            fns = (rpc("list_functions") or {}).get("data", {}).get("items", [])
            mf = next((f for f in fns if f["name"] == "main"), fns[0])
            s.chk("web", "wt_disasm", ((rpc("disasm", {"func": mf["name"], "count": 16}) or {}).get("data", {}).get("count", 0)) > 0)
            s.chk("web", "wt_mid_ir", ((rpc("mid_ir", {"func": mf["name"]}) or {}).get("data", {}).get("block_count", 0)) > 0)
            dc, dr = rpc("decompile", {"func": mf["name"], "format": "c"}) or {}, rpc("decompile", {"func": mf["name"], "format": "rs"}) or {}
            s.chk("web", "wt_decompile_c", bool(dc.get("ok") and dc["data"]["code"] and dc["data"]["source_map"]))
            s.chk("web", "wt_decompile_rs", bool(dr.get("ok") and dr["data"]["code"] and dr["data"]["source_map"]))
            s.chk("web", "wt_run_gndql", ((rpc("run_gndql", {"query": "select A, N from function(A, N, _, _)."}) or {}).get("data", {}).get("row_count", 0)) > 0)
            rpc("set_comment", {"addr": mf["addr"], "text": "wt-audit"})
            rev1 = (rpc("info") or {}).get("data", {}).get("revision")
            s.chk("web", "wt_set_comment_rev", rev1 == rev0 + 1, f"{rev0}->{rev1}")
            s.chk("web", "wt_load_elf17", json.loads(call(3, elf17.read_bytes())[1]).get("ok") is True)
            cw = (rpc("cwe_scan") or {}).get("data", {}).get("findings", [])
            s.chk("web", "wt_cwe_f1", any("134" in str(f.get("cwe")) and f.get("fidelity") == "F1" for f in cw))
            for _ in range(5): rpc("info")
            pb = struct.unpack("<I", call(8)[1])[0]
            for _ in range(100):
                assert (rpc("info") or {}).get("ok") is True
                rpc("disasm", {"func": mf["name"], "count": 8})
            pa = struct.unpack("<I", call(8)[1])[0]
            s.chk("web", "wt_loop_100_no_leak", pa == pb, f"{pb}->{pa}")
            s.chk("web", "wt_adv_alloc0", struct.unpack("<I", call(5, 0)[1])[0] == 0)
            s.chk("web", "wt_adv_allocmax", struct.unpack("<I", call(5, 0xFFFFFFFF)[1])[0] == 0)
            s.chk("web", "wt_adv_null", struct.unpack("<Q", call(6, struct.pack("<II", 0, 10))[1])[0] == 0)
            s.chk("web", "wt_adv_bad_json", json.loads(call(4, b"{bad")[1]).get("ok") is False)
            s.chk("web", "wt_adv_bad_utf8", json.loads(call(4, b"\xff\xfe")[1]).get("ok") is False)
            s.chk("web", "wt_adv_trunc_elf", json.loads(call(3, elf01.read_bytes()[:24])[1]).get("ok") is False)
        except Exception as exc:
            s.chk("web", "wt_exception", False, str(exc))
        finally:
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", "replace")
            s.chk("web", "wt_exit_0", proc.wait(timeout=15) == 0, err[:140])


class McpClient:
    def __init__(self, gndli: Path, sleigh_dir: Path, cache_dir: Path) -> None:
        self.proc = subprocess.Popen([str(gndli), "mcp", "--sleigh-dir", str(sleigh_dir), "--cache", str(cache_dir)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._id = 0

    def send(self, data: bytes) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def recv(self) -> bytes:
        assert self.proc.stdout
        ln = self.proc.stdout.readline()
        if not ln:
            raise RuntimeError(f"mcp EOF: {self.proc.stderr.read().decode('utf-8', 'replace')[:240] if self.proc.stderr else ''}")
        return ln

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[dict[str, Any], bytes]:
        self._id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        self.send(json.dumps(req).encode() + b"\n")
        raw = self.recv()
        return json.loads(raw), raw

    def tool(self, name: str, args: dict[str, Any] | None = None) -> tuple[dict[str, Any], bool, bytes]:
        resp, raw = self.rpc("tools/call", {"name": name, "arguments": args or {}})
        res = resp["result"]
        return json.loads(res["content"][0]["text"]), bool(res.get("isError", False)), raw

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stop_proc(self.proc)


def test_mcp(s: Suite, repo: Path, gndli: Path, sleigh_dir: Path, cache_dir: Path) -> None:
    o2, o0 = repo / "eval" / "corpus_out" / "gcc" / "O2", repo / "eval" / "corpus_out" / "gcc" / "O0"
    elf01, elf17 = o2 / "01_control_flow.elf", o2 / "17_cwe134_format_string.elf"
    elf04, elf05, elf13 = o0 / "04_nested_structs.elf", o0 / "05_linked_list.elf", o0 / "13_cff_obfuscated.elf"
    dirs = {"sleigh_dir": str(sleigh_dir), "cache_dir": str(cache_dir)}
    mc = McpClient(gndli, sleigh_dir, cache_dir)
    try:
        r, _ = mc.rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "w5", "version": "1"}})
        s.chk("mcp", "initialize", "protocolVersion" in r.get("result", {}))
        mc.send(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n\n')
        r, _ = mc.rpc("ping")
        s.chk("mcp", "ping_notif_and_blank_line", r.get("id") == 2 and "result" in r, str(r))

        tools = mc.rpc("tools/list")[0].get("result", {}).get("tools", [])
        bad_t = [t["name"] for t in tools if re.search(r"write.*(c|file|disk|export)", t["name"], re.I)]
        s.chk("mcp", "tools_list_no_write_c", len(tools) >= 25 and not bad_t, f"n={len(tools)} bad={bad_t}")
        uris = [x["uri"] for x in mc.rpc("resources/list")[0].get("result", {}).get("resources", [])]
        s.chk("mcp", "resources_list", "gondeli://project/info" in uris)

        mc.send(b"{not json\n")
        s.chk("mcp", "err_32700", json.loads(mc.recv()).get("error", {}).get("code") == -32700)
        mc.send(b'{"jsonrpc":"1.0","id":90,"method":"ping"}\n')
        s.chk("mcp", "err_32600", json.loads(mc.recv()).get("error", {}).get("code") == -32600)
        s.chk("mcp", "err_32601", mc.rpc("no/such/method")[0].get("error", {}).get("code") == -32601)
        r_ut = mc.rpc("tools/call", {"name": "no_such_tool_xyz", "arguments": {}})[0]
        s.chk("mcp", "err_unknown_tool", "error" in r_ut or r_ut.get("result", {}).get("isError") is True)
        s.chk("mcp", "err_32602", mc.rpc("tools/call", {"arguments": {}})[0].get("error", {}).get("code") == -32602)

        mc.send(b'{"jsonrpc":"2.0","id":99,"method":"ping","x":"' + b"a" * (8 * 1024 * 1024 + 128) + b'"}\n')
        s.chk("mcp", "oversized_line_rejected", json.loads(mc.recv()).get("error", {}).get("code") == -32600)
        s.chk("mcp", "alive_after_oversized", "result" in mc.rpc("ping")[0])

        ld, err, _ = mc.tool("load_binary", {"path": str(elf17), **dirs})
        s.chk("mcp", "load_17", not err and ld.get("isa_loaded") is True, str(ld)[:160])
        s.chk("mcp", "resources_read", "contents" in mc.rpc("resources/read", {"uri": "gondeli://project/info"})[0].get("result", {}))
        fns, err, _ = mc.tool("list_functions", {"limit": 100})
        items = fns.get("items", [])
        s.chk("mcp", "list_functions", not err and bool(items))
        mf = next((f for f in items if f["name"] == "main"), items[0])
        cwe, err, _ = mc.tool("cwe_scan", {"limit": 100})
        s.chk("mcp", "cwe_scan_f1", not err and any("134" in str(f.get("cwe")) and f.get("fidelity") == "F1" for f in cwe.get("items", [])))
        dec, err, _ = mc.tool("decompile", {"func": "main", "format": "c"})
        s.chk("mcp", "decompile_17", not err and bool(dec.get("code")) and bool(dec.get("source_map")))

        for mb in (512, 1024, 4096):
            bd, _, raw = mc.tool("decompile", {"func": "main", "format": "c", "max_bytes": mb})
            s.chk("mcp", f"budget_dec_{mb}", len(raw.rstrip(b"\r\n")) <= mb, f"len={len(raw.rstrip(b'\\r\\n'))} trunc={bd.get('truncated')}")
            bs, _, raws = mc.tool("list_symbols", {"limit": 500, "max_bytes": mb})
            s.chk("mcp", f"budget_sym_{mb}", len(raws.rstrip(b"\r\n")) <= mb, f"len={len(raws.rstrip(b'\\r\\n'))} trunc={bs.get('truncated')}")

        ov, err, _ = mc.tool("source_overlay", {"func": "main"})
        mapped = [ln for ln in ov.get("lines", []) if ln.get("addrs")]
        rt_ok = False
        if mapped:
            ln0, a0 = mapped[0]["line"], mapped[0]["addrs"][0]
            rt_ok = ln0 in mc.tool("source_overlay", {"func": "main", "addr": a0})[0].get("matching_lines", []) and a0 in mc.tool("source_overlay", {"func": "main", "line": ln0})[0].get("line", {}).get("addrs", [])
        s.chk("mcp", "source_overlay_rt", not err and rt_ok)

        rev0 = mc.tool("project_info")[0]["revision"]
        cm, err, _ = mc.tool("set_comment", {"addr": mf["entry"], "text": "mcp-note"})
        s.chk("mcp", "set_comment", not err and cm["revision"] == rev0 + 1)
        rev1 = cm["revision"]
        _, b_err, _ = mc.tool("batch_mutate", {"ops": [
            {"op": "set_comment", "addr": mf["entry"], "text": "SHOULD_ROLLBACK"},
            {"op": "set_symbol", "addr": mf["entry"], "name": "   "},
            {"op": "set_comment", "addr": mf["entry"], "text": "NEVER"},
        ]})
        rev2 = mc.tool("project_info")[0]["revision"]
        s.chk("mcp", "batch_mutate_atomic", b_err and rev2 == rev1 and "SHOULD_ROLLBACK" not in json.dumps(mc.tool("source_overlay", {"func": "main"})[0]))

        vr, err, _ = mc.tool("verify_rungs", {"rungs": ["f0"]})
        s.chk("mcp", "verify_rungs_f0", not err and any(o.get("rung") == "F0" and o.get("status") == "Pass" for o in vr.get("outcomes", [])))
        ec1, e1, _ = mc.tool("export_c", {"max_bytes": 262144})
        ec2, e2, _ = mc.tool("export_c", {"max_bytes": 262144})
        s.chk("mcp", "export_c_det", not e1 and not e2 and ec1.get("read_only") is True and ec1.get("source_digest") == ec2.get("source_digest"))
        sx, err, _ = mc.tool("symbex_reach", {"func": "main", "max_paths": 32, "max_depth": 16})
        s.chk("mcp", "symbex_reach", not err and sx.get("paths_explored", -1) >= 0)
        sb, err, _ = mc.tool("sys_boot", {"board": "riscv64_virt", "hex": RV64_HELLO_HEX, "quanta": 10})
        s.chk("mcp", "sys_boot_rv64", not err and sb.get("uart") == "HELLO RV64\n" and sb.get("valid_for_memory_corruption_poc") is True, str(sb)[:160])
        la, err, _ = mc.tool("loader_agent_analyze", {"hex": CORTEX_M_HINT_HEX})
        s.chk("mcp", "loader_agent_cm", not err and any(k in str(la.get("candidates", [])).lower() for k in ("thumb", "arm")))

        sp_ok, e_ok, _ = mc.tool("spec_synth_validate", {"model": TOY_SPEC_MODEL, "probe": {"vectors": [{"name": "movi", "bytes": [1, 42], "expected_mnemonic": "movi", "expected_len": 2, "expected_regs": {"r0": 42}}]}})
        sp_bad, _, _ = mc.tool("spec_synth_validate", {"model": TOY_SPEC_MODEL, "probe": {"vectors": [{"name": "bad", "bytes": [1, 42], "expected_regs": {"r0": 99}}]}})
        sp_inc, _, _ = mc.tool("spec_synth_validate", {"model": {**TOY_SPEC_MODEL, "extra_lines": ['@include "/etc/passwd"']}, "probe": {"vectors": [{"bytes": [0, 0]}]}})
        s.chk("mcp", "spec_synth_pass_fail", not e_ok and sp_ok.get("passed") is True and sp_bad.get("passed") is False, f"ok={sp_ok.get('passed')} bad={sp_bad.get('passed')}")
        s.chk("mcp", "spec_synth_include_blocked", sp_inc.get("passed") is False and sp_inc.get("failed_rung") == 1)
        spin_model = {**TOY_SPEC_MODEL, "constructors": [*TOY_SPEC_MODEL["constructors"], {"table": None, "display": "spin", "pattern": "op=0x04", "actions": None, "body": "goto inst_start;"}]}
        t0 = time.monotonic()
        sp_cap, cap_err, _ = mc.tool("spec_synth_validate", {"model": spin_model, "probe": {"vectors": [{"name": "spin", "bytes": [4, 0], "max_insns": 10**18, "expected_regs": {"r0": 0}}]}})
        s.chk("mcp", "spec_synth_max_insns_capped", not cap_err and sp_cap.get("passed") is True and (time.monotonic() - t0) < 15.0, f"dt={time.monotonic()-t0:.2f}s passed={sp_cap.get('passed')} err={cap_err}")

        if Path("/dev/zero").exists():
            s.chk("mcp", "load_dev_zero_rejected", mc.tool("load_binary", {"path": "/dev/zero"})[1])

        mc.tool("load_binary", {"path": str(elf04), **dirs})
        f04 = mc.tool("list_functions", {"limit": 100})[0].get("items", [])
        f04_names = [f["name"] for f in f04]
        s.chk("mcp", "void_ptr_score_record", mc.tool("set_prototype", {"func": "score_record", "ret": "uint64_t", "params": ["void *"]})[1] and mc.tool("set_type", {"func": "score_record", "param_index": 0, "type": "const void *"})[1])
        s.chk("mcp", "param_index_cap", mc.tool("set_type", {"func": "score_record", "param_index": 100_000_000, "type": "int"})[1])
        sr_entry = next((f["entry"] for f in f04 if f["name"] == "score_record"), None)
        if sr_entry:
            s.chk("mcp", "void_ptr_batch_rename_blocked", mc.tool("batch_mutate", {"ops": [
                {"op": "set_symbol", "addr": sr_entry, "name": "renamed_bypass"},
                {"op": "set_prototype", "func": "renamed_bypass", "ret": "uint64_t", "params": ["void *"]},
            ]})[1])
        op_fn = next((n for n in ("_init", "_fini", "main") if n in f04_names), None)
        s.chk("mcp", "opaque_fn_present", op_fn is not None)
        if op_fn:
            op_r, op_e, _ = mc.tool("set_prototype", {"func": op_fn, "ret": "void", "params": ["void *"]})
            tid = (op_r.get("summary") or {}).get("type_id")
            s.chk("mcp", "void_ptr_typeid_reuse_blocked", (not op_e) and tid is not None and mc.tool("set_type", {"func": "score_record", "type": {"kind": "type_id", "id": tid}})[1], f"op_fn={op_fn} op_e={op_e} tid={tid}")

        mc.tool("load_binary", {"path": str(elf05), **dirs})
        s.chk("mcp", "void_ptr_reverse_list", mc.tool("set_prototype", {"func": "reverse_list", "ret": "void *", "params": ["void *"]})[1])
        mc.tool("load_binary", {"path": str(elf01), **dirs})
        s.chk("mcp", "void_ptr_opaque_allowed", not mc.tool("set_prototype", {"func": "main", "ret": "int", "params": ["int", "char *", "void *"]})[1])

        mc.tool("load_binary", {"path": str(elf13), **dirs})
        dp, err, _ = mc.tool("deobf_probe", {"func": "flattened_fn"})
        s.chk("mcp", "deobf_probe_13", not err and isinstance(dp, dict), str(dp)[:140])

        mc.tool("load_binary", {"path": str(elf01), **dirs})
        wn, err, _ = mc.tool("wavefront_next", {"reset": True})
        if not err and wn.get("token"):
            wc, cerr, _ = mc.tool("wavefront_complete", {"token": wn["token"]})
            s.chk("mcp", "wavefront_rt", not cerr and wc.get("count", -1) >= 0)
        else:
            s.chk("mcp", "wavefront_rt", not err and wn.get("done") is True, str(wn)[:120])
    finally:
        mc.close()


def test_cli(s: Suite, repo: Path, gndli: Path, sleigh_dir: Path, cache_dir: Path, tmp: Path) -> None:
    o2 = repo / "eval" / "corpus_out" / "gcc" / "O2"
    elf01, elf17 = o2 / "01_control_flow.elf", o2 / "17_cwe134_format_string.elf"
    rv = tmp / "rv64.bin"
    rv.write_bytes(bytes.fromhex(RV64_HELLO_HEX))
    sc = ["--sleigh-dir", str(sleigh_dir), "--cache", str(cache_dir)]
    for name, argv, want in (
        ("help", ["--help"], 0), ("version", ["--version"], 0), ("bad_sub", ["no_such_cmd"], 2),
        ("info", ["info", str(elf01), "--json"], 0), ("load", ["load", str(elf01), "--wal", str(tmp / "p.wal"), "--json"], 0),
        ("disasm", ["disasm", str(elf01), "--func", "main", "--count", "8", *sc, "--json"], 0),
        ("decompile", ["decompile", str(elf01), "--func", "main", "--format", "c", *sc], 0),
        ("emu", ["emu", str(elf01), "--max-insns", "20", *sc, "--json"], 0),
        ("sys", ["sys", "riscv64_virt", "--image", str(rv), "--quanta", "10", *sc, "--json"], 0),
        ("query", ["query", str(elf17), "--cwe-scan", *sc, "--json"], 0),
        ("verify", ["verify", str(elf01), "--rungs", "f0", *sc, "--json"], 0),
        ("diff", ["diff", str(elf01), str(elf17), "--json"], 0),
    ):
        r = run_cmd([str(gndli), *argv], timeout=120.0)
        s.chk("cli", name, r.returncode == want, f"rc={r.returncode} err={r.stderr.decode('utf-8', 'replace')[:120]}")


def _ws_open(host: str, port: int, key: bytes = b"dGhlIHNhbXBsZSBub25jZQ==") -> tuple[socket.socket, bytes]:
    sk = socket.create_connection((host, port), timeout=3.0)
    sk.settimeout(3.0)
    sk.sendall(b"GET / HTTP/1.1\r\n" + f"Host: {host}:{port}\r\n".encode() + b"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key + b"\r\nSec-WebSocket-Version: 13\r\n\r\n")
    buf = b""
    while b"\r\n\r\n" not in buf and len(buf) < 65536:
        c = sk.recv(4096)
        if not c:
            break
        buf += c
    return sk, buf


def _ws_send(sk: socket.socket, op: int, data: bytes, *, fin: bool = True, masked: bool = True, rsv: int = 0) -> None:
    b0, mb, n = (0x80 if fin else 0) | ((rsv & 7) << 4) | (op & 0xF), (0x80 if masked else 0), len(data)
    hdr = bytes([b0, mb | n]) if n < 126 else (struct.pack("!BBH", b0, mb | 126, n) if n < 65536 else struct.pack("!BBQ", b0, mb | 127, n))
    if masked:
        mk = os.urandom(4)
        sk.sendall(hdr + mk + bytes(b ^ mk[i & 3] for i, b in enumerate(data)))
    else:
        sk.sendall(hdr + data)


def _ws_recv(sk: socket.socket) -> tuple[int, bytes]:
    def rx(n: int) -> bytes:
        b = bytearray()
        while len(b) < n:
            c = sk.recv(n - len(b))
            if not c:
                raise EOFError
            b.extend(c)
        return bytes(b)
    b0, b1 = rx(2)
    op, ln = b0 & 0xF, b1 & 0x7F
    if ln == 126: (ln,) = struct.unpack("!H", rx(2))
    elif ln == 127: (ln,) = struct.unpack("!Q", rx(8))
    return op, rx(ln) if ln else b""


def _ws_close_code(sk: socket.socket) -> int | None:
    try:
        op, d = _ws_recv(sk)
        return struct.unpack("!H", d[:2])[0] if op == 8 and len(d) >= 2 else None
    except (EOFError, OSError):
        return None


def _start_srv(cmd: list[str]) -> tuple[subprocess.Popen[bytes], str, int]:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout
    ln = proc.stdout.readline().decode("utf-8", "replace").strip()
    if not ln:
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        stop_proc(proc)
        raise RuntimeError(f"server failed: {err[:240]}")
    host, ps = json.loads(ln)["bind"].rsplit(":", 1)
    return proc, host, int(ps)


def test_ws(s: Suite, gndli: Path) -> None:
    proc, host, port = _start_srv([str(gndli), "collab", "--bind", "127.0.0.1:0", "--max-clients", "2", "--json"])
    try:
        key = b"dGhlIHNhbXBsZSBub25jZQ=="
        acc = base64.b64encode(hashlib.sha1(key + WS_GUID).digest())
        c1, h1 = _ws_open(host, port, key)
        c2, h2 = _ws_open(host, port, key)
        c3, h3 = _ws_open(host, port, key)
        c3.close()
        s.chk("ws", "loopback_bind", host == "127.0.0.1")
        s.chk("ws", "handshake_accept", b"101" in h1 and acc in h1 and b"101" in h2)
        s.chk("ws", "max_clients_503", b"503" in h3, h3[:80].decode("latin1"))

        _ws_send(c1, 1, b'{"type":"hello","client":"alice"}')
        s.chk("ws", "welcome", json.loads(_ws_recv(c1)[1]).get("type") == "welcome")
        _ws_send(c2, 1, b'{"type":"hello","client":"bob"}'); _ws_recv(c2)
        _ws_send(c1, 1, b'{"type":"push","base_rev":0,"ops_hex":"deadbeef","digest":""}')
        ack, bc = json.loads(_ws_recv(c1)[1]), json.loads(_ws_recv(c2)[1])
        s.chk("ws", "push_broadcast", ack.get("type") == "ack" and ack.get("rev") == 1 and bc.get("type") == "commit" and bc.get("rev") == 1)
        _ws_send(c2, 1, b'{"type":"push","base_rev":0,"ops_hex":"cafe","digest":""}')
        conf = json.loads(_ws_recv(c2)[1])
        s.chk("ws", "stale_conflict", conf.get("type") == "conflict" and conf.get("expected_rev") == 1)
        _ws_send(c2, 1, b'{"type":"sync","since_rev":0}')
        s.chk("ws", "sync_snapshot", len(json.loads(_ws_recv(c2)[1]).get("commits", [])) == 1)
        _ws_send(c1, 9, b"hi"); s.chk("ws", "ping_pong", _ws_recv(c1) == (10, b"hi"))
        _ws_send(c1, 1, b'{"type":"syn', fin=False); _ws_send(c1, 0, b'c","since_rev":0}', fin=True)
        s.chk("ws", "fragment_reassembly", json.loads(_ws_recv(c1)[1]).get("type") == "snapshot")
        c1.close(); c2.close(); time.sleep(0.05)

        for name, fn, want in (
            ("unmasked_1002", lambda k: _ws_send(k, 1, b"{}", masked=False), 1002),
            ("rsv_1002", lambda k: _ws_send(k, 1, b"{}", rsv=1), 1002),
            ("oversized_1009", lambda k: k.sendall(struct.pack("!BBQ", 0x81, 0x80 | 127, 5 * 1024 * 1024) + b"\0\0\0\0"), 1009),
            ("bad_utf8_1007", lambda k: _ws_send(k, 1, b"\xff\xfe\x80"), 1007),
        ):
            sk, _ = _ws_open(host, port)
            fn(sk)
            s.chk("ws", name, _ws_close_code(sk) == want)
            sk.close(); time.sleep(0.03)

        with socket.create_connection((host, port), timeout=3.0) as hs:
            hs.settimeout(3.0)
            try: hs.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: " + b"A" * 20000 + b"\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError): pass
            try: resp = hs.recv(4096)
            except (ConnectionResetError, socket.timeout): resp = b""
        s.chk("ws", "oversized_http_hdr", b"431" in resp or b"400" in resp, resp[:80].decode("latin1"))
    finally:
        stop_proc(proc)


def _http_raw(host: str, port: int, req: bytes) -> tuple[int, dict[str, str], bytes]:
    with socket.create_connection((host, port), timeout=3.0) as sk:
        sk.settimeout(3.0); buf = bytearray()
        try: sk.sendall(req)
        except (BrokenPipeError, ConnectionResetError): pass
        while len(buf) < 32 * 1024 * 1024:
            try: c = sk.recv(16384)
            except (socket.timeout, ConnectionResetError, BrokenPipeError): break
            if not c: break
            buf.extend(c)
    sep = buf.find(b"\r\n\r\n")
    if sep == -1: return 0, {}, bytes(buf)
    lines = bytes(buf[:sep]).decode("latin1").split("\r\n")
    parts = lines[0].split(" ", 2)
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return code, {k.strip().lower(): v.strip() for ln in lines[1:] if ":" in ln for k, v in [ln.split(":", 1)]}, bytes(buf[sep + 4:])


def test_http(s: Suite, repo: Path, gndli: Path, wasm: Path, gisa: Path, tmp: Path) -> None:
    root = tmp / "web_root"
    shutil.copytree(repo / "crates" / "gndli-web" / "web", root)
    secret = tmp / "outside.txt"; secret.write_text("TOP_SECRET", encoding="utf-8")
    os.symlink(secret, root / "escape.txt")
    isa_dir = tmp / "isa_root"
    isa_dir.mkdir(parents=True, exist_ok=True)
    staged_isa = isa_dir / "x86_LE_64_default.gisa"
    if gisa.is_file():
        shutil.copy2(gisa, staged_isa)
    proc, host, port = _start_srv([
        str(gndli), "web", "--bind", "127.0.0.1:0",
        "--static-dir", str(root), "--wasm", str(wasm),
        "--isa-dir", str(isa_dir), "--json",
    ])
    try:
        s.chk("http", "loopback_bind", host == "127.0.0.1")
        c, h_root, b = _http_raw(host, port, b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        s.chk("http", "get_root_200", c == 200 and b"Gondeli" in b)
        csp = h_root.get("content-security-policy", "")
        s.chk("http", "csp_worker_and_wasm", "worker-src 'self'" in csp and "'wasm-unsafe-eval'" in csp, csp[:160])
        c, _, b = _http_raw(host, port, b"HEAD / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        s.chk("http", "head_root_200", c == 200 and b == b"")
        c, h, b = _http_raw(host, port, b"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        s.chk("http", "get_wasm_hdrs", c == 200 and h.get("content-type") == "application/wasm" and h.get("x-content-type-options") == "nosniff" and h.get("cross-origin-opener-policy") == "same-origin" and h.get("cross-origin-embedder-policy") == "require-corp" and len(b) == wasm.stat().st_size)
        raw_etag = h.get("etag", "")
        s.chk("http", "wasm_etag_present", bool(raw_etag), raw_etag)
        if raw_etag:
            c304, _, b304 = _http_raw(host, port, f"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\nIf-None-Match: {raw_etag}\r\n\r\n".encode("latin1"))
            s.chk("http", "wasm_etag_304", c304 == 304 and b304 == b"", f"code={c304} len={len(b304)}")
        cg, hg, bg = _http_raw(host, port, b"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\n\r\n")
        gz_ok = cg == 200 and hg.get("content-encoding") == "gzip" and "accept-encoding" in hg.get("vary", "").lower()
        if gz_ok:
            try:
                gz_ok = gzip.decompress(bg) == wasm.read_bytes()
            except OSError:
                gz_ok = False
        s.chk("http", "wasm_gzip_roundtrip", gz_ok, f"code={cg} enc={hg.get('content-encoding')} gz_len={len(bg)}")
        gz_etag = hg.get("etag", "")
        if gz_etag:
            cg304, _, bg304 = _http_raw(host, port, f"GET /gndli_web.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept-Encoding: gzip\r\nIf-None-Match: {gz_etag}\r\n\r\n".encode("latin1"))
            s.chk("http", "wasm_gzip_304", cg304 == 304 and bg304 == b"", f"code={cg304} len={len(bg304)}")
        if staged_isa.is_file():
            ci, _, bi = _http_raw(host, port, b"GET /isa/index.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            idx_items = json.loads(bi.decode("utf-8")) if ci == 200 and bi else []
            s.chk("http", "isa_index_json", ci == 200 and any(it.get("filename") == "x86_LE_64_default.gisa" for it in idx_items), f"code={ci} n={len(idx_items)}")
            cf, _, bf = _http_raw(host, port, b"GET /isa/x86_LE_64_default.gisa HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            s.chk("http", "isa_fetch_file", cf == 200 and bf == staged_isa.read_bytes(), f"code={cf} len={len(bf)}")
            ct, _, _ = _http_raw(host, port, b"GET /isa/../index.html HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            s.chk("http", "isa_trav_blocked", ct in {400, 403, 404}, f"code={ct}")
        for name, raw, allowed in (
            ("trav_raw", b"GET /../../etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {403, 404}),
            ("trav_pct", b"GET /%2e%2e/%2e%2e/etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {403, 404}),
            ("trav_slash", b"GET /..%2f..%2fetc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {403, 404}),
            ("nul_raw", b"GET /index.html\x00.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {400, 403, 404}),
            ("nul_pct", b"GET /index.html%00.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {400, 403, 404}),
            ("post_405", b"POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {405}),
            ("symlink_escape", b"GET /escape.txt HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", {403, 404}),
            ("hdr_16k", b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nX-A: " + b"A" * 20000 + b"\r\n\r\n", {400, 431}),
            ("wb_ws_bad_origin", b"GET /workbench/ws HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://evil.example\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n", {403}),
        ):
            c, _, b = _http_raw(host, port, raw)
            s.chk("http", name, c in allowed and b"TOP_SECRET" not in b and b"root:x:0:0" not in b, f"code={c}")
        with socket.create_connection((host, port), timeout=3.0) as wsk:
            wsk.settimeout(3.0)
            wsk.sendall(b"GET /workbench/ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
            wbuf = b""
            while b"\r\n\r\n" not in wbuf:
                wbuf += wsk.recv(4096)
            s.chk("http", "wb_ws_upgrade_101", wbuf.startswith(b"HTTP/1.1 101 "), wbuf.split(b"\r\n", 1)[0].decode("latin1"))
    finally:
        stop_proc(proc)
    sproc, shost, sport = _start_srv([str(gndli), "web", "--bind", "127.0.0.1:0", "--static-dir", str(root), "--secure", "--json"])
    try:
        sc, _, _ = _http_raw(shost, sport, b"GET /workbench/ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n")
        s.chk("http", "wb_ws_secure_403", sc == 403, f"code={sc}")
    finally:
        stop_proc(sproc)


def test_ffi(s: Suite, repo: Path, ffi_rel: Path, ffi_dbg: Path, gisa: Path, elf17: Path, tmp: Path) -> None:
    hdr = repo / "crates" / "gndli-ffi" / "include" / "gondeli.h"
    s.chk("ffi", "header_and_so_exist", hdr.is_file() and ffi_rel.is_file())
    if not (hdr.is_file() and ffi_rel.is_file()):
        return
    hdr_syms = set(re.findall(r"\b(gndli_[a-z0-9_]+)\s*\(", hdr.read_text(encoding="utf-8")))
    nm = run_cmd(["nm", "-D", "--defined-only", str(ffi_rel)], timeout=15.0)
    so_syms = {ln.split()[-1] for ln in nm.stdout.decode("utf-8", "replace").splitlines() if " T gndli_" in ln}
    s.chk("ffi", "symbol_parity_1to1", hdr_syms == so_syms and len(hdr_syms) >= 19, f"miss={sorted(hdr_syms - so_syms)} extra={sorted(so_syms - hdr_syms)}")

    drv = tmp / "ffi_torture.c"; drv.write_text(FFI_DRIVER_C, encoding="utf-8")
    gcc = shutil.which("gcc"); s.chk("ffi", "gcc_available", gcc is not None)
    if not gcc:
        return
    pc, pb = tmp / "ap.c", tmp / "ap"
    pc.write_text("int main(void){return 0;}\n", encoding="utf-8")
    has_asan = run_cmd([gcc, "-std=c11", "-fsanitize=address,undefined", str(pc), "-o", str(pb)]).returncode == 0 and run_cmd([str(pb)]).returncode == 0
    cfgs: list[tuple[str, Path, list[str]]] = [("release_c11", ffi_rel, [])]
    if ffi_dbg.is_file(): cfgs.append(("debug_c11", ffi_dbg, []))
    if has_asan: cfgs.append(("release_asan_ubsan", ffi_rel, ["-fsanitize=address,undefined"]))
    for label, lib_p, flags in cfgs:
        ob = tmp / f"ffi_{label}"
        cc = run_cmd([gcc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", *flags, f"-I{hdr.parent}", str(drv), str(lib_p), f"-Wl,-rpath,{lib_p.parent}", "-lpthread", "-o", str(ob)], timeout=30.0)
        s.chk("ffi", f"compile_{label}", cc.returncode == 0, cc.stderr.decode("utf-8", "replace")[:220])
        if cc.returncode == 0:
            env = {**os.environ, **({"ASAN_OPTIONS": "detect_leaks=1"} if flags else {})}
            rr = run_cmd([str(ob), str(gisa), str(elf17)], env=env, timeout=60.0)
            s.chk("ffi", f"run_{label}", rr.returncode == 0, f"{rr.stdout.decode('utf-8','replace').strip()} {rr.stderr.decode('utf-8','replace')[:180]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gondeli v2 Wave 5 clean-room E2E & adversarial suite.")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--sleigh-dir", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--target-dir", type=Path, default=None)
    ap.add_argument("--gndli-bin", type=str, default=None)
    ap.add_argument("--wasm", type=str, default=None)
    ap.add_argument("--ffi-lib", type=str, default=None)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--only", type=str, default="web,mcp,cli,ws,http,ffi")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)
    repo, sleigh_dir = args.repo.resolve(), resolve_sleigh_dir(args.sleigh_dir)
    selected = {x.strip() for x in args.only.split(",") if x.strip()}
    o2 = repo / "eval" / "corpus_out" / "gcc" / "O2"
    elf01, elf17 = o2 / "01_control_flow.elf", o2 / "17_cwe134_format_string.elf"

    with tempfile.TemporaryDirectory(prefix="gndli_w5_e2e_") as td:
        tmp = Path(td)
        target_dir = args.target_dir.resolve() if args.target_dir else tmp / "target"
        cache_dir = args.cache_dir.resolve() if args.cache_dir else tmp / "gisa_cache"
        gndli, wasm, ffi_rel, ffi_dbg = ensure_builds(repo, target_dir, selected, args)
        gisa = ensure_x86_gisa(gndli, elf01, sleigh_dir, cache_dir) if (selected & {"web", "ffi", "http"}) else cache_dir / "x86_LE_64_default__gcc.gisa"
        suite = Suite()
        if "web" in selected: test_web(suite, repo, wasm, gisa, elf01, elf17, tmp)
        if "mcp" in selected: test_mcp(suite, repo, gndli, sleigh_dir, cache_dir)
        if "cli" in selected: test_cli(suite, repo, gndli, sleigh_dir, cache_dir, tmp)
        if "ws" in selected: test_ws(suite, gndli)
        if "http" in selected: test_http(suite, repo, gndli, wasm, gisa, tmp)
        if "ffi" in selected: test_ffi(suite, repo, ffi_rel, ffi_dbg, gisa, elf17, tmp)
        ps = run_cmd(["pgrep", "-af", "gndli (mcp|collab|web)"], timeout=5.0)
        strays = [
            ln for ln in ps.stdout.decode("utf-8", "replace").splitlines()
            if len(ln.split(None, 2)) >= 3
            and ln.split(None, 2)[1] == str(gndli)
            and ln.split(None, 2)[2].startswith(("mcp", "collab", "web"))
        ]
        suite.chk("env", "zero_stray_children", not strays, "; ".join(strays[:4]))

    rep = suite.summary()
    print(json.dumps(rep, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return 0 if rep["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
