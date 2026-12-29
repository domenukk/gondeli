#!/usr/bin/env python3
"""T3 system conformance, security-boundary, determinism, and latency runner for `gndli-system`.

Builds a standalone release harness against the local `gndli-system` workspace crate covering:
  1. MMU & trust domains (`x86_paging`, `aarch64_vmsa`, `riscv_sv`+`Pmp`, `armv8m_sau`+`MPU`,
     `x86_smm`, `aarch64_el3`), including cross-world TLB isolation & Round 1 regressions.
  2. `SmmuV3` IOMMU rogue DMA, atomic page-straddle rejection, `TLBI_NH_ALL`, bounded `EventQueue`.
  3. `EventQueue` total order, `BusRouter` overlap/overflow, `FidelityReport`, `GicV3` `PMR`/
     preemption/`1023`/`EOIR`/security/`ICACTIVER`, `Nvic` `ITNS`, corrupt-snapshot rejection.
  4. `GndliPluginV1` ABI validation, in-process panic `catch_unwind`, null/partial snapshot
     `ttd_supported = false`, and optional dynamic C `.so` plugin roundtrip.
  5. `Chip` watchpoint-removal MMIO/firewall isolation & RAM->MMIO straddling-store handling.
  6. GDB RSP malformed/RLE-bomb fuzzing (0 panics/OOM), 4-ISA `target.xml` validation
     (`roxmltree` + Python `xml.etree.ElementTree`), and `bs`/`bc` deterministic reverse execution.
  7. Bare-metal `aarch64_virt`, `riscv64_virt`, `dual_chip_soc` multi-run determinism & mid-flight
     snapshot/restore bit-exact replay, plus 64 MiB `Machine` snapshot/restore `< 1 ms` latency.
  8. `FuzzDriver` 2-branch crackme coverage growth, `CmpLogTable`, `Crash`/`Timeout`, RAM/reg
     isolation, `< 1 ms` restore latency, and zero-RWX host mapping audit.

Requires `--sleigh-dir` or `$GONDELI_SLEIGH_DIR` unless `--offline` is passed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True

GOOD_C_PLUGIN = r"""
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
typedef struct {
    uint8_t magic[8]; uint32_t abi_version; uint8_t fidelity; uint8_t reserved[3];
    const uint8_t *name; size_t name_len; uint64_t mmio_size;
    int32_t (*create)(const uint8_t *, size_t, void **);
    void (*destroy)(void *);
    int32_t (*mmio_read)(void *, uint64_t, uint8_t *, size_t);
    int32_t (*mmio_write)(void *, uint64_t, const uint8_t *, size_t);
    int32_t (*tick)(void *, uint64_t, uint64_t);
    int32_t (*irq_ack)(void *, uint32_t);
    int32_t (*snapshot_len)(void *, size_t *);
    int32_t (*snapshot_write)(void *, uint8_t *, size_t, size_t *);
    int32_t (*snapshot_restore)(void *, const uint8_t *, size_t);
} GndliPluginV1;
static const char NAME[] = "t3-c-plugin";
typedef struct { uint32_t reg; } Ctx;
static int32_t c_create(const uint8_t *cfg, size_t len, void **out) {
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx)); if (!c) return -1;
    if (cfg && len >= 4) memcpy(&c->reg, cfg, 4);
    *out = c; return 0;
}
static void c_destroy(void *ctx) { free(ctx); }
static int32_t c_read(void *ctx, uint64_t off, uint8_t *buf, size_t len) {
    if (off != 0 || len > 4) return -2; memcpy(buf, &((Ctx *)ctx)->reg, len); return 0;
}
static int32_t c_write(void *ctx, uint64_t off, const uint8_t *data, size_t len) {
    if (off != 0 || len > 4) return -2; memcpy(&((Ctx *)ctx)->reg, data, len); return 0;
}
static int32_t c_slen(void *ctx, size_t *out) { (void)ctx; *out = 4; return 0; }
static int32_t c_swrite(void *ctx, uint8_t *buf, size_t cap, size_t *out) {
    if (cap < 4) return -6; memcpy(buf, &((Ctx *)ctx)->reg, 4); *out = 4; return 0;
}
static int32_t c_srestore(void *ctx, const uint8_t *data, size_t len) {
    if (len != 4) return -7; memcpy(&((Ctx *)ctx)->reg, data, 4); return 0;
}
static const GndliPluginV1 VT = {
    {'G','N','D','L','I','P','L','G'}, 1, 1, {0,0,0},
    (const uint8_t *)NAME, sizeof(NAME) - 1, 0x100,
    c_create, c_destroy, c_read, c_write, NULL, NULL, c_slen, c_swrite, c_srestore,
};
const GndliPluginV1 *gndli_plugin_v1(void) { return &VT; }
"""

NULL_C_PLUGIN = "const void *gndli_plugin_v1(void) { return (const void *)0; }\n"

RUST_MAIN = r"""
mod mmu;
mod sys;

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use gndli_sleigh::{CompiledIsa, LanguageRegistry};
use serde::Serialize;

#[derive(Serialize)]
pub struct CheckRow { pub group: String, pub name: String, pub ok: bool, pub detail: String }

#[derive(Serialize)]
pub struct Report {
    pub offline: bool, pub passed: usize, pub failed: usize, pub total: usize,
    pub peak_rss_mib: f64, pub checks: Vec<CheckRow>,
    pub metrics: serde_json::Map<String, serde_json::Value>,
}

pub struct Runner {
    pub checks: Vec<CheckRow>,
    pub metrics: serde_json::Map<String, serde_json::Value>,
}

impl Runner {
    fn new() -> Self { Self { checks: Vec::new(), metrics: serde_json::Map::new() } }
    pub fn check(&mut self, group: &str, name: &str, ok: bool, detail: impl Into<String>) {
        self.checks.push(CheckRow { group: group.into(), name: name.into(), ok, detail: detail.into() });
    }
    pub fn metric(&mut self, key: &str, val: serde_json::Value) { self.metrics.insert(key.into(), val); }
}

fn load_isa(sleigh_dir: &Path, cache_dir: &Path, lang: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    Arc::new(
        LanguageRegistry::load_or_refresh_cached(sleigh_dir, cache_dir, lang, cspec)
            .expect("load isa"),
    )
}

fn vm_hwm_mib() -> f64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else { return 0.0; };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
            return (kb / 1024.0 * 10.0).round() / 10.0;
        }
    }
    0.0
}

fn main() {
    let a: Vec<String> = env::args().collect();
    let (sleigh_arg, cache_dir, plugin_dir, xml_dir) = (&a[1], PathBuf::from(&a[2]), PathBuf::from(&a[3]), PathBuf::from(&a[4]));
    let (snap_iters, det_runs, out_json) = (a[5].parse().unwrap(), a[6].parse().unwrap(), PathBuf::from(&a[7]));
    let offline = sleigh_arg == "NONE";
    let mut r = Runner::new();
    mmu::run_all(&mut r);
    sys::run_offline(&mut r, &plugin_dir);
    if !offline {
        let sd = Path::new(sleigh_arg);
        let isas = sys::Isas {
            x86: load_isa(sd, &cache_dir, "x86:LE:64:default", Some("gcc")),
            a64: load_isa(sd, &cache_dir, "AARCH64:LE:64:v8A", Some("default")),
            arm: load_isa(sd, &cache_dir, "ARM:LE:32:v8", Some("default")),
            rv64: load_isa(sd, &cache_dir, "RISCV:LE:64:default", Some("gcc")),
        };
        sys::run_online(&mut r, &isas, &xml_dir, snap_iters, det_runs);
    }
    let rwx = gndli_jit::check_no_rwx();
    r.check("hygiene", "no_rwx_mappings", rwx.is_empty(), format!("{rwx:?}"));
    let passed = r.checks.iter().filter(|c| c.ok).count();
    let total = r.checks.len();
    let rep = Report { offline, passed, failed: total - passed, total, peak_rss_mib: vm_hwm_mib(), checks: r.checks, metrics: r.metrics };
    fs::write(&out_json, serde_json::to_string_pretty(&rep).unwrap()).unwrap();
}
"""

RUST_MMU = r"""
use std::collections::BTreeMap;
use gndli_system::mmu::aarch64_vmsa::{encode_tcr_el1, encode_vtcr_el2};
use gndli_system::mmu::armv8m_sau::{MPU_CTRL_ENABLE, MPU_CTRL_PRIVDEFENA, SAU_CTRL_ALLNS, SAU_CTRL_ENABLE};
use gndli_system::mmu::riscv_sv::{PMP_L, PMP_R, PMP_W, PMP_X};
use gndli_system::mmu::x86_paging::{CR0_WP, CR4_LA57, CR4_PAE, CR4_PGE, CR4_SMAP, CR4_SMEP, EFER_NXE, PTE_G, PTE_NX, PTE_P, PTE_PS, PTE_U, PTE_W};
use gndli_system::mmu::*;
use gndli_system::trust::{AccessKind as AK, SecurityState as SS};
use crate::Runner;
use TranslationFaultKind as TFK;

fn rq(vaddr: u64, kind: AK, priv_level: u8, security: SS) -> TranslateRequest {
    TranslateRequest { vaddr, kind, priv_level, security }
}

pub fn run_all(r: &mut Runner) {
    test_x86(r); test_a64_vmsa(r); test_riscv(r); test_sau_mpu(r); test_x86_smm(r); test_a64_el3(r);
}

fn x86_map4k(mem: &mut SparsePhysMem, cr3: u64, va: u64, pa: u64, flags: u64) -> u64 {
    let (pdpt, pd, pt, up) = (cr3 + 0x1000, cr3 + 0x2000, cr3 + 0x3000, PTE_P | PTE_W | PTE_U);
    mem.set_u64_le(cr3 + ((va >> 39) & 0x1ff) * 8, pdpt | up);
    mem.set_u64_le(pdpt + ((va >> 30) & 0x1ff) * 8, pd | up);
    mem.set_u64_le(pd + ((va >> 21) & 0x1ff) * 8, pt | up);
    let pte = pt + ((va >> 12) & 0x1ff) * 8;
    mem.set_u64_le(pte, (pa & !0xfff) | flags);
    pte
}

fn test_x86(r: &mut Runner) {
    let mut mem = SparsePhysMem::new();
    let (cr3, va, pa) = (0x1_0000u64, 0x40_1234u64, 0x20_0000u64);
    let pte = x86_map4k(&mut mem, cr3, va, pa, PTE_P | PTE_W | PTE_U);
    let mut m = X86Paging::new(cr3);
    let nc4 = [0x0000_8000_0000_0000u64, 0xFFFF_7FFF_FFFF_FFFF, 0x7FFF_FFFF_FFFF_FFFF].iter()
        .all(|&b| matches!(m.translate(rq(b, AK::Read, 0, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::NonCanonical));
    r.check("x86_paging", "noncanon_4lvl", nc4 && m.is_canonical(0x0000_7FFF_FFFF_FFFF) && m.is_canonical(0xFFFF_8000_0000_0000), "");

    m.cr4 |= CR4_LA57;
    let nc5 = [0x0100_0000_0000_0000u64, 0xFEFF_FFFF_FFFF_FFFF].iter()
        .all(|&b| matches!(m.translate(rq(b, AK::Read, 0, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::NonCanonical));
    let (cr3_5, va5) = (0x5_0000u64, 0xFF00_0000_0000_1000u64);
    mem.set_u64_le(cr3_5 + ((va5 >> 48) & 0x1ff) * 8, (cr3_5 + 0x1000) | PTE_P | PTE_W | PTE_U);
    x86_map4k(&mut mem, cr3_5 + 0x1000, va5, 0x33_0000, PTE_P | PTE_W);
    m.reload_cr3(cr3_5, true);
    let w5 = matches!(m.translate(rq(va5 | 0x45, AK::Read, 1, SS::NonSecure), &mut mem), Ok(t) if t.paddr == 0x33_0045);
    mem.set_u64_le(cr3_5 + ((va5 >> 48) & 0x1ff) * 8, (cr3_5 + 0x1000) | PTE_P | PTE_PS);
    m.invalidate_all();
    let ps5 = matches!(m.translate(rq(va5, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::ReservedBit);
    r.check("x86_paging", "la57_noncanon_walk_rsvd", nc5 && w5 && ps5, "");
    m.cr4 &= !CR4_LA57; m.reload_cr3(cr3, true);

    let pml4e = cr3 + ((va >> 39) & 0x1ff) * 8;
    let orig = mem.read_u64_le(pml4e).unwrap();
    mem.set_u64_le(pml4e, orig | PTE_PS);
    let ps4 = matches!(m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::ReservedBit);
    mem.set_u64_le(pml4e, orig);
    mem.set_u64_le(pte, pa | PTE_P | (1u64 << 50)); m.invalidate_all();
    let rpa = matches!(m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::ReservedBit);
    mem.set_u64_le(pte, pa | PTE_P | PTE_NX); m.efer &= !EFER_NXE; m.invalidate_all();
    let nxe0 = matches!(m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::ReservedBit);
    m.efer |= EFER_NXE;
    let nxe1 = m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_ok()
        && m.translate(rq(va, AK::Exec, 1, SS::NonSecure), &mut mem).is_err();
    r.check("x86_paging", "reserved_bits_and_nxe", ps4 && rpa && nxe0 && nxe1, "");

    let pde_2m = cr3 + 0x2000 + ((0x60_0000u64 >> 21) & 0x1ff) * 8;
    mem.set_u64_le(pde_2m, 0x80_2000 | PTE_P | PTE_W | PTE_PS); m.invalidate_all();
    let m2 = matches!(m.translate(rq(0x60_0000, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::MisalignedSuperpage);
    mem.set_u64_le(pde_2m, 0x80_1000 | PTE_P | PTE_W | PTE_PS | PTE_G);
    let _ = m.translate(rq(0x60_0567, AK::Read, 1, SS::NonSecure), &mut mem).unwrap();
    mem.set_u64_le(pde_2m, 0); m.cr4 |= CR4_PGE; m.reload_cr3(cr3, false);
    let kept = m.translate(rq(0x60_2000, AK::Read, 1, SS::NonSecure), &mut mem).is_ok();
    m.invlpg(0x60_3000);
    let gone = m.translate(rq(0x60_1000, AK::Read, 1, SS::NonSecure), &mut mem).is_err();
    let pdpte_1g = cr3 + 0x1000 + ((0x4000_0000u64 >> 30) & 0x1ff) * 8;
    mem.set_u64_le(pdpte_1g, 0x8000_4000 | PTE_P | PTE_W | PTE_PS);
    let m1g = matches!(m.translate(rq(0x4000_0000, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::MisalignedSuperpage);
    r.check("x86_paging", "superpage_and_global_tlb", m2 && m1g && kept && gone, "");

    mem.set_u64_le(pte, pa | PTE_P | PTE_U); m.invalidate_all();
    m.cr0 &= !CR0_WP; let wp0 = m.translate(rq(va, AK::Write, 1, SS::NonSecure), &mut mem).is_ok();
    m.cr0 |= CR0_WP; let wp1 = m.translate(rq(va, AK::Write, 1, SS::NonSecure), &mut mem).is_err();
    m.cr4 |= CR4_SMEP | CR4_SMAP; m.rflags_ac = false;
    let smep = m.translate(rq(va, AK::Exec, 1, SS::NonSecure), &mut mem).is_err();
    let smap0 = m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_err();
    m.rflags_ac = true;
    let smap1 = m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_ok();
    m.cr4 &= !CR4_PAE;
    let pae0 = m.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_err();
    r.check("x86_paging", "wp_smep_smap_pae", wp0 && wp1 && smep && smap0 && smap1 && pae0, "");
}

pub fn a64_map4k(mem: &mut SparsePhysMem, l0: u64, va: u64, out: u64, leaf: u64, tbl: u64) -> u64 {
    let (l1, l2, l3) = (l0 + 0x1000, l0 + 0x2000, l0 + 0x3000);
    mem.set_u64_le(l0 + ((va >> 39) & 0x1ff) * 8, l1 | 0b11 | tbl);
    mem.set_u64_le(l1 + ((va >> 30) & 0x1ff) * 8, l2 | 0b11);
    mem.set_u64_le(l2 + ((va >> 21) & 0x1ff) * 8, l3 | 0b11);
    let pte = l3 + ((va >> 12) & 0x1ff) * 8;
    mem.set_u64_le(pte, (out & !0xfff) | 0b11 | (1 << 10) | leaf);
    pte
}

fn test_a64_vmsa(r: &mut Runner) {
    let mut mem = SparsePhysMem::new();
    let (s1, s2, va, ipa, pa) = (0x1_0000u64, 0x2_0000u64, 0x5000u64, 0x4_0000u64, 0x8_0000u64);
    a64_map4k(&mut mem, s1, va, ipa, 0b01 << 6, 0);
    for off in [0u64, 0x1000, 0x2000, 0x3000] { a64_map4k(&mut mem, s2, s1 + off, s1 + off, 0b01 << 6, 0); }
    a64_map4k(&mut mem, s2, ipa, pa, 0b01 << 6, 0);
    let mut v = Aarch64Vmsa::new();
    v.configure_stage1(s1, 16, Granule::Kb4); v.configure_stage2(s2, 16, Granule::Kb4, 2);
    let s12 = matches!(v.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Ok(t) if t.paddr == pa)
        && v.translate(rq(va, AK::Write, 1, SS::NonSecure), &mut mem).is_err();
    mem.set_u64_le(s2 + 0x3000 + (((s1 + 0x3000) >> 12) & 0x1ff) * 8, 0);
    v.tlbi_all();
    let ptw = matches!(v.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.stage == 2);
    r.check("aarch64_vmsa", "s1_s2_and_ptw_fault", s12 && ptw, "");

    v.s2_enabled = false;
    v.tcr_el1 = encode_tcr_el1(25, Granule::Kb4, 25, Granule::Kb4);
    r.check("aarch64_vmsa", "t0sz_gap", matches!(v.translate(rq(0x80_0000_0000, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::NonCanonical), "");
    v.tcr_el1 = 16 | (1 << 23); v.tlbi_all();
    r.check("aarch64_vmsa", "unused_tg1_ignored", v.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_ok(), "");
    v.configure_stage1(s1, 16, Granule::Kb4);
    r.check("aarch64_vmsa", "el0_writable_implies_pxn", v.translate(rq(va, AK::Exec, 1, SS::NonSecure), &mut mem).is_err(), "");
    let rs = v.translate(rq(va, AK::Read, 1, SS::Secure), &mut mem);
    let rns = v.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem);
    r.check("aarch64_vmsa", "tlb_cross_world_isolated",
        matches!(rs, Ok(t) if t.security == SS::Secure) && matches!(rns, Ok(t) if t.security == SS::NonSecure),
        format!("s={rs:?} ns={rns:?}"));

    a64_map4k(&mut mem, 0x3_0000, 0x6000, 0x9_0000, 0b01 << 6, (1<<63)|(1<<62)|(1<<61)|(1<<60)|(1<<59));
    v.configure_stage1(0x3_0000, 16, Granule::Kb4);
    let h = matches!(v.translate(rq(0x6000, AK::Read, 1, SS::Secure), &mut mem), Ok(t) if t.security == SS::NonSecure)
        && v.translate(rq(0x6000, AK::Write, 1, SS::Secure), &mut mem).is_err()
        && v.translate(rq(0x6000, AK::Exec, 1, SS::Secure), &mut mem).is_err()
        && v.translate(rq(0x6000, AK::Read, 0, SS::Secure), &mut mem).is_err();
    r.check("aarch64_vmsa", "hierarchical_overrides", h, "");

    mem.set_u64_le(0x4_0000, 0x4_4000 | 3); mem.set_u64_le(0x4_4000, 0x4_8000 | 3);
    mem.set_u64_le(0x4_8000 + 40, 0x10_0000 | 3 | (1 << 10));
    v.configure_stage1(0x4_0000, 24, Granule::Kb16);
    let g16 = matches!(v.translate(rq(0x1_4321, AK::Read, 1, SS::NonSecure), &mut mem), Ok(t) if t.paddr == 0x10_0321 && t.page_size == 16384);
    mem.set_u64_le(0x10_0000, 0x11_0000 | 3); mem.set_u64_le(0x11_0000, 0x12_0000 | 3);
    mem.set_u64_le(0x12_0000 + 24, 0x20_0000 | 3 | (1 << 10));
    v.configure_stage1(0x10_0000, 16, Granule::Kb64);
    let g64 = matches!(v.translate(rq(0x3_abcd, AK::Read, 1, SS::NonSecure), &mut mem), Ok(t) if t.paddr == 0x20_abcd && t.page_size == 65536);
    r.check("aarch64_vmsa", "granules_16k_64k", g16 && g64, "");

    let mut bad_s2 = Aarch64Vmsa::new();
    bad_s2.s2_enabled = true; bad_s2.vttbr_el2 = 0x2_0000;
    bad_s2.vtcr_el2 = encode_vtcr_el2(39, Granule::Kb4, 2);
    a64_map4k(&mut mem, 0x2_0000, 0, 0x5_0000, 0b11 << 6, 0);
    r.check("aarch64_vmsa", "s2_invalid_sl0_rejected", bad_s2.translate(rq(0, AK::Read, 1, SS::NonSecure), &mut mem).is_err(), "");
}

fn test_riscv(r: &mut Runner) {
    let mut mem = SparsePhysMem::new();
    let (l2, l1, l0, va) = (0x1_0000u64, 0x1_1000u64, 0x1_2000u64, 0x1000u64);
    mem.set_u64_le(l2, ((l1 >> 12) << 10) | 1); mem.set_u64_le(l1, ((l0 >> 12) << 10) | 1);
    let pte = l0 + 8;
    mem.set_u64_le(pte, ((0x5_0000 >> 12) << 10) | 0b0100_0111); // V|R|W|A, D=0
    let mut sv = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 1, l2 >> 12));
    let nc = matches!(sv.translate(rq(0x40_0000_0000, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::NonCanonical)
        && matches!(sv.translate(rq(0xFFFF_FFBF_FFFF_FFFF, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::NonCanonical);
    r.check("riscv_sv", "sv39_noncanon", nc, "");

    sv.svadu = false;
    let d0 = sv.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem).is_ok()
        && matches!(sv.translate(rq(va, AK::Write, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::AccessFlag);
    r.check("riscv_sv", "d0_tlb_no_bypass", d0, "");

    let mut svp = RiscvSv::new(RiscvSv::encode_satp(SvMode::Sv39, 1, l2 >> 12));
    svp.svadu = true; svp.enforce_pmp = true;
    svp.pmp.write_addr(0, 0x1_0000 >> 2); svp.pmp.write_addr(1, 0x1_3000 >> 2);
    svp.pmp.write_cfg(1, PmpMatch::Tor.to_cfg_bits() | PMP_R);
    svp.pmp.write_addr(2, 0x5_0000 >> 2); svp.pmp.write_addr(3, 0x5_1000 >> 2);
    svp.pmp.write_cfg(3, PmpMatch::Tor.to_cfg_bits() | PMP_R | PMP_W);
    r.check("riscv_sv", "svadu_pmp_write_checked", matches!(svp.translate(rq(va, AK::Write, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::PmpFault), "");

    let rw = [0u64, 8].iter().all(|&x| {
        mem.set_u64_le(pte, ((0x5_0000 >> 12) << 10) | 1 | 4 | x | 64); sv.invalidate_all();
        matches!(sv.translate(rq(va, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::ReservedBit)
    });
    mem.set_u64_le(l1 + 8, (1 << 10) | 1 | 2 | 64);
    let ma = matches!(sv.translate(rq(0x20_0000, AK::Read, 1, SS::NonSecure), &mut mem), Err(ref f) if f.kind == TFK::MisalignedSuperpage);
    r.check("riscv_sv", "reserved_and_misaligned", rw && ma, "");

    let mut pmp = Pmp::new();
    let def = pmp.check(0x1000, 4, RiscvPriv::Machine, AK::Write)
        && !pmp.check(0x1000, 4, RiscvPriv::Supervisor, AK::Read)
        && !pmp.check(0x1000, 4, RiscvPriv::User, AK::Read);
    pmp.write_addr(0, 0x1000 >> 2); pmp.write_addr(1, 0x2000 >> 2);
    pmp.write_cfg(1, PMP_L | PmpMatch::Tor.to_cfg_bits() | PMP_R);
    let lck = !pmp.write_cfg(1, PMP_R | PMP_W | PMP_X) && !pmp.write_addr(1, 0x9000 >> 2)
        && !pmp.write_addr(0, 0) && !pmp.check(0x1000, 4, RiscvPriv::Machine, AK::Write)
        && pmp.check(0x1000, 4, RiscvPriv::Machine, AK::Read);
    r.check("riscv_sv", "pmp_defaults_and_lock", def && lck, "");
}

fn test_sau_mpu(r: &mut Runner) {
    let mut sau = Sau::new(8);
    sau.ctrl = SAU_CTRL_ALLNS; let d1 = sau.attribute(0x1000, &NoIdau).security == SauSecurity::NonSecure;
    sau.ctrl = SAU_CTRL_ENABLE | SAU_CTRL_ALLNS; let e1 = sau.attribute(0x1000, &NoIdau).security == SauSecurity::Secure;
    sau.regions[0] = SauRegion::new(0x1000, 0x2FFF, false, true);
    sau.regions[1] = SauRegion::new(0x1800, 0x27FF, true, true);
    let ov = sau.attribute(0x2000, &NoIdau).security == SauSecurity::Secure;
    let idau = TableIdau { regions: vec![
        IdauRegion { start: 0x3000, end: 0x3FFF, security: SauSecurity::Secure, exempt: false, region: 1 },
        IdauRegion { start: 0x4000, end: 0x4FFF, security: SauSecurity::NonSecure, exempt: false, region: 2 },
    ]};
    sau.regions[2] = SauRegion::new(0x3000, 0x3FFF, true, true);
    sau.regions[3] = SauRegion::new(0x4000, 0x4FFF, true, true);
    let prec = sau.attribute(0x3000, &idau).security == SauSecurity::Secure
        && sau.attribute(0x4000, &idau).security == SauSecurity::NonSecureCallable;
    let sg = sau.check_access(0x4000, SS::NonSecure, AK::Exec, &idau).is_err()
        && sau.check_sg(0x4000, SS::NonSecure, &idau) == Ok(SS::Secure)
        && sau.check_sg(0x3000, SS::NonSecure, &idau).is_err();
    let mut mpu = Armv8mMpu::new(8);
    mpu.ctrl = MPU_CTRL_ENABLE | MPU_CTRL_PRIVDEFENA;
    mpu.regions[0] = MpuRegion::new(0x1000, 0x1FFF, 0b01, true, true);
    let xn = mpu.check_access(0x1000, false, AK::Exec).is_err();
    mpu.regions[1] = MpuRegion::new(0x1000, 0x1FFF, 0b01, false, true);
    r.check("armv8m_sau", "allns_overlap_idau_sg_mpu", d1 && e1 && ov && prec && sg && xn && mpu.check_access(0x1000, true, AK::Read).is_err(), "");
}

fn test_x86_smm(r: &mut Runner) {
    let mut smm = X86Smm::new(0x1000_0000, 0x10_0000);
    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN));
    let open = smm.check_access(0xA0000, 4, AK::Read).is_ok() && smm.check_access(0xA0000, 4, AK::DmaWrite).is_err();
    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_CLS));
    let cls = smm.check_access(0xA0000, 4, AK::Read).is_err() && smm.check_access(0x1000_0000, 4, AK::Write).is_err();
    assert!(smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN | SMRAMC_D_LCK));
    let lck = smm.is_locked() && (smm.smramc() & SMRAMC_D_OPEN) == 0
        && !smm.write_smramc(SMRAMC_G_SMRAME | SMRAMC_D_OPEN)
        && smm.check_access(0x9FFFF, 4, AK::Write).is_err() && smm.check_access(0x1000_0000, 4, AK::DmaRead).is_err();
    let _ = smm.enter_smm(0x4000, BTreeMap::new(), SS::NonSecure).unwrap();
    let rsm = smm.check_access(0xA0000, 4, AK::Write).is_ok()
        && smm.rsm().unwrap().prev_security == SS::NonSecure && !smm.in_smm() && smm.rsm().is_err();
    r.check("x86_smm", "open_cls_dlck_rsm", open && cls && lck && rsm, "");
}

fn test_a64_el3(r: &mut Runner) {
    let mut e = Aarch64El3::new(ExceptionLevel::El1, SS::NonSecure);
    let blk = e.check_mmio_access(SS::Secure, 0x1000).is_err() && e.check_mmio_access(SS::Root, 0x1000).is_err()
        && e.check_sysreg_access(ExceptionLevel::El3, None, "SCR_EL3").is_err();
    e.scr_el3 |= ScrEl3::SMD; let smd = e.smc(0, 0x100).is_err(); e.scr_el3 &= !ScrEl3::SMD;
    e.smc(7, 0x1234).unwrap();
    let in3 = e.current_el == ExceptionLevel::El3 && e.security == SS::Root;
    let fr = e.eret().unwrap();
    let ret = fr.el == ExceptionLevel::El1 && fr.security == SS::NonSecure && e.security == SS::NonSecure;
    e.spsr_el1 = 3 << 2;
    r.check("aarch64_el3", "gates_smc_eret", blk && smd && in3 && ret && e.eret().is_err(), "");
}
"""

RUST_SYS = r"""
use core::ffi::c_void;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use gndli_core::Address;
use gndli_emu::{Emulator, PagePerm};
use gndli_sleigh::CompiledIsa;
use gndli_system::*;
use gndli_system::trust::{AccessKind as AK, SecurityState as SS};
use crate::Runner;
use crate::mmu::a64_map4k;

pub struct Isas { pub x86: Arc<CompiledIsa>, pub a64: Arc<CompiledIsa>, pub arm: Arc<CompiledIsa>, pub rv64: Arc<CompiledIsa> }

fn unhex(s: &str) -> Vec<u8> {
    let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
    b.chunks_exact(2).map(|c| u8::from_str_radix(core::str::from_utf8(c).unwrap(), 16).unwrap()).collect()
}

pub fn run_offline(r: &mut Runner, plugin_dir: &Path) {
    test_event_queue(r); test_iommu(r); test_bus_gic_nvic_fidelity(r); test_corrupt_snaps(r); test_plugins(r, plugin_dir);
}

pub fn run_online(r: &mut Runner, isas: &Isas, xml_dir: &Path, snap_iters: usize, det_runs: usize) {
    test_wp_and_straddle(r, &isas.x86); test_gdb(r, isas, xml_dir);
    test_boards(r, isas, det_runs); test_snap_latency(r, &isas.a64, snap_iters); test_fuzz(r, &isas.x86, snap_iters);
}

fn test_event_queue(r: &mut Runner) {
    let mut q = EventQueue::new();
    q.schedule(SimTime(20), ChipId(0), DeviceId(0), EventKind::Custom(4));
    q.schedule(SimTime(10), ChipId(1), DeviceId(0), EventKind::Custom(3));
    let cancel_id = q.schedule(SimTime(10), ChipId(0), DeviceId(1), EventKind::Custom(99));
    q.schedule(SimTime(10), ChipId(0), DeviceId(0), EventKind::Custom(1));
    q.schedule(SimTime(10), ChipId(0), DeviceId(0), EventKind::Custom(2));
    assert!(q.cancel(cancel_id));
    let order: Vec<_> = q.pop_due(SimTime(100)).into_iter().map(|e| e.kind).collect();
    r.check("time", "event_queue_total_order", order == [EventKind::Custom(1), EventKind::Custom(2), EventKind::Custom(3), EventKind::Custom(4)], "");
}

fn test_iommu(r: &mut Runner) {
    let mut mem = SparsePhysMem::new();
    let mut sm = SmmuV3::new("smmu0", 15);
    let e_un = sm.dma_read(1, 0x1000, SS::NonSecure, &mut mem, &mut [0u8; 4]);
    let e_oob = sm.dma_read(u32::MAX, 0x1000, SS::NonSecure, &mut mem, &mut [0u8; 4]);
    sm.configure_stream(2, StreamTableEntry::abort()).unwrap();
    let e_ab = sm.dma_write(2, 0x1000, SS::NonSecure, &mut mem, b"abcd");
    r.check("iommu", "unconf_oob_abort",
        matches!(e_un, Err(ref e) if e.kind == SmmuEventKind::UnconfiguredStream)
        && matches!(e_oob, Err(ref e) if e.kind == SmmuEventKind::BadStreamId)
        && matches!(e_ab, Err(ref e) if e.kind == SmmuEventKind::SteAbort), "");

    let l0 = 0x1_0000u64;
    let pte_rw = a64_map4k(&mut mem, l0, 0x1000, 0x2_0000, 0b00 << 6, 0);
    a64_map4k(&mut mem, l0, 0x2000, 0x2_1000, 0b10 << 6, 0);
    mem.write_slice(0x2_0FFE, &[0x55, 0x55]); mem.write_slice(0x2_1000, &[0xBB; 4]);
    sm.configure_stream(3, StreamTableEntry::from_cd(ContextDescriptor { asid: 1, ttbr0: l0, t0sz: 16, granule: Granule::Kb4, valid: true })).unwrap();
    let ok_w = sm.dma_write(3, 0x1000, SS::NonSecure, &mut mem, b"HI").is_ok();
    let straddle = sm.dma_write(3, 0x1FFE, SS::NonSecure, &mut mem, &[1,2,3,4]).is_err() && mem.get_u8(0x2_0FFE) == 0x55 && mem.get_u8(0x2_1000) == 0xBB;
    let ov = sm.dma_write(3, u64::MAX - 2, SS::NonSecure, &mut mem, &[1; 4]).is_err();
    mem.set_u64_le(pte_rw, 0); sm.submit_command(SmmuCommand::TlbiNhAll);
    r.check("iommu", "s1_atomic_straddle_tlbi", ok_w && straddle && ov && sm.dma_write(3, 0x1000, SS::NonSecure, &mut mem, b"X").is_err(), "");

    a64_map4k(&mut mem, l0, 0x1000, 0x2_0000, 0b00 << 6, 0); sm.submit_command(SmmuCommand::CfgiAll);
    let ts = sm.translate(3, 0x1000, false, SS::Secure, &mut mem);
    let tns = sm.translate(3, 0x1000, false, SS::NonSecure, &mut mem);
    r.check("iommu", "iotlb_cross_world_isolated",
        matches!(ts, Ok(t) if t.security == SS::Secure) && matches!(tns, Ok(t) if t.security == SS::NonSecure), format!("s={ts:?} ns={tns:?}"));

    let s2 = 0x5_0000u64;
    for p in [l0, l0+0x1000, l0+0x2000, l0+0x3000, 0x2_0000] { a64_map4k(&mut mem, s2, p, p, 0b11 << 6, 0); }
    let mut nv = Aarch64Vmsa::new(); nv.configure_stage1(l0, 16, Granule::Kb4); nv.configure_stage2(s2, 16, Granule::Kb4, 2);
    sm.configure_stream(4, StreamTableEntry { config: StreamConfig::Nested(Box::new(nv)), cd: Some(ContextDescriptor { asid: 1, ttbr0: l0, t0sz: 16, granule: Granule::Kb4, valid: false }), vmid: 1, valid: true }).unwrap();
    r.check("iommu", "nested_rejects_invalid_cd", matches!(sm.translate(4, 0x1000, false, SS::NonSecure, &mut mem), Err(ref e) if e.kind == SmmuEventKind::BadCd), "");

    sm.set_max_events(32);
    for _ in 0..1000 { let _ = sm.dma_read(999, 0, SS::NonSecure, &mut mem, &mut [0u8; 4]); }
    r.check("iommu", "eventq_bounded", sm.events().len() <= 32, "");
}

fn test_bus_gic_nvic_fidelity(r: &mut Runner) {
    let mut bus = BusRouter::new();
    bus.map(0x1000, Box::new(Pl011Uart::new("u0", None))).unwrap();
    let ov = matches!(bus.map(0x1800, Box::new(Pl011Uart::new("u1", None))), Err(BusError::Overlap { .. }))
        && matches!(bus.map(u64::MAX - 0x100, Box::new(Pl011Uart::new("u2", None))), Err(BusError::Overflow { .. }))
        && matches!(bus.read(&BusTxn::cpu(ChipId(0), u64::MAX, 4, AK::Read, SS::NonSecure, 1), &mut [0u8; 4]), Err(BusError::Overflow { .. }));
    r.check("bus", "overlap_and_overflow", ov, "");

    bus.read_u32(BusTxn::cpu(ChipId(0), 0x1018, 4, AK::Read, SS::NonSecure, 1)).unwrap();
    let f1 = bus.fidelity().report().valid_for_memory_corruption_poc();
    bus.map(0x2000, Box::new(StubPeripheral::new("st", 0x100, 1))).unwrap();
    let f2 = bus.fidelity().report().valid_for_memory_corruption_poc();
    bus.read_u32(BusTxn::cpu(ChipId(0), 0x2000, 4, AK::Read, SS::NonSecure, 1)).unwrap();
    let f3 = !bus.fidelity().report().valid_for_memory_corruption_poc();
    let mut b2 = BusRouter::new(); b2.map(0x3000, Box::new(UnmodeledPeripheral::new("unm", 0x100))).unwrap();
    let tu = BusTxn::cpu(ChipId(0), 0x3000, 4, AK::Read, SS::NonSecure, 1);
    let f4 = matches!(b2.read_u32(tu), Err(BusError::Unmodeled { .. }));
    b2.add_stub_override(StubOverride { component: "ovr".into(), start: 0x3000, size: 0x100, read_value: 7, reason: "t".into() }).unwrap();
    let f5 = b2.read_u32(tu) == Ok(7) && !b2.fidelity().report().valid_for_memory_corruption_poc();
    r.check("fidelity", "valid_for_poc_gates", f1 && f2 && f3 && f4 && f5, "");

    let mut g = GicV3::new("gic");
    g.enable_irq(32).unwrap(); g.enable_irq(33).unwrap(); g.set_priority(32, 0x80).unwrap(); g.set_priority(33, 0x40).unwrap();
    g.set_pmr(0x80).unwrap(); g.set_pending(32).unwrap();
    let pmr = g.iar(None).unwrap() == GICV3_SPURIOUS_IRQ;
    g.set_pmr(0xff).unwrap(); let iar32 = g.iar(None).unwrap() == 32;
    g.set_pending(33).unwrap(); let sn = g.snapshot().unwrap();
    let pre = g.iar(None).unwrap() == 33; g.eoir(33).unwrap();
    let eoi = !g.is_active(33).unwrap() && g.is_active(32).unwrap();
    g.restore(&sn).unwrap();
    r.check("gicv3", "pmr_preempt_eoir_snap", pmr && iar32 && pre && eoi && g.is_active(32).unwrap() && g.is_pending(33).unwrap(), "");

    let ns_ic = BusTxn::cpu(ChipId(0), 0x0384, 4, AK::Write, SS::NonSecure, 1);
    g.write(0x0384, &ns_ic, &1u32.to_le_bytes()).unwrap();
    r.check("gicv3", "icactiver_updates_running_prio", !g.is_active(32).unwrap() && g.running_priority().unwrap() == 0xff, format!("rp={:#x}", g.running_priority().unwrap()));
    g.set_group(40, IrqGroup::Group0).unwrap();
    let sr = BusTxn::cpu(ChipId(0), 0x0084, 4, AK::Read, SS::Secure, 3);
    let (mut bef, mut aft) = ([0u8; 4], [0u8; 4]); g.read(0x0084, &sr, &mut bef).unwrap();
    g.write(0x0084, &BusTxn::cpu(ChipId(0), 0x0084, 4, AK::Write, SS::NonSecure, 1), &u32::MAX.to_le_bytes()).unwrap();
    g.read(0x0084, &sr, &mut aft).unwrap();
    r.check("gicv3", "ns_cannot_modify_igroupr", bef == aft, format!("{bef:?}->{aft:?}"));

    let mut nv = Nvic::new("nvic"); nv.enable_irq(5);
    let nw = BusTxn::cpu(ChipId(0), 0x080, 4, AK::Write, SS::NonSecure, 1);
    nv.write(0x080, &nw, &(1u32 << 5).to_le_bytes()).unwrap();
    let blk = nv.is_enabled(5); nv.set_non_secure(5, true);
    nv.write(0x080, &nw, &(1u32 << 5).to_le_bytes()).unwrap();
    r.check("nvic", "itns_security_mask", blk && !nv.is_enabled(5), "");
}

fn test_corrupt_snaps(r: &mut Runner) {
    let mut g = GicV3::new("gic");
    let mut cg = vec![0u8; 57]; cg[0] = 7; cg.extend_from_slice(&[0, 0xff, 1, 1, 1, 0]);
    r.check("snapshots", "gic_short_priority_rejected", g.restore(&cg).is_err(), "");
    let mut nv = Nvic::new("nvic");
    r.check("snapshots", "nvic_short_ipr_rejected", nv.restore(&[0u8; 36]).is_err(), "");
    let mut u = Uart16550::new("u", None);
    let mut cu = vec![0u8, 0, 100]; cu.extend_from_slice(&[0; 11]);
    r.check("snapshots", "uart_bad_reg_shift_rejected", u.restore(&cu).is_err(), "");
    let mut sv = RiscvSv::new(0);
    r.check("snapshots", "riscv_pmp_short_rejected", sv.restore(&[0u8; 9]).is_err(), "");
}

unsafe extern "C-unwind" fn ok_create(_: *const u8, _: usize, out: *mut *mut c_void) -> i32 {
    unsafe { *out = Box::into_raw(Box::new(0u32)).cast(); } GNDLI_PLUGIN_OK
}
unsafe extern "C-unwind" fn ok_destroy(ctx: *mut c_void) {
    if !ctx.is_null() { let _ = unsafe { Box::from_raw(ctx.cast::<u32>()) }; }
}
unsafe extern "C-unwind" fn ok_read(_: *mut c_void, _: u64, buf: *mut u8, len: usize) -> i32 {
    unsafe { core::slice::from_raw_parts_mut(buf, len) }.fill(0x42); GNDLI_PLUGIN_OK
}
unsafe extern "C-unwind" fn ok_write(_: *mut c_void, _: u64, _: *const u8, _: usize) -> i32 { GNDLI_PLUGIN_OK }
unsafe extern "C-unwind" fn panic_read(_: *mut c_void, _: u64, _: *mut u8, _: usize) -> i32 { panic!("boom"); }
unsafe extern "C-unwind" fn panic_destroy(_: *mut c_void) { panic!("boom"); }
unsafe extern "C-unwind" fn slen_stub(_: *mut c_void, o: *mut usize) -> i32 { unsafe { *o = 4; } GNDLI_PLUGIN_OK }

fn test_plugins(r: &mut Runner, plugin_dir: &Path) {
    let name = b"t3-plg";
    let base = GndliPluginV1 {
        magic: GNDLI_PLUGIN_MAGIC, abi_version: GNDLI_PLUGIN_ABI_V1, fidelity: 1, reserved: [0; 3],
        name: name.as_ptr(), name_len: name.len(), mmio_size: 0x100,
        create: Some(ok_create), destroy: Some(ok_destroy), mmio_read: Some(ok_read), mmio_write: Some(ok_write),
        tick: None, irq_ack: None, snapshot_len: None, snapshot_write: None, snapshot_restore: None,
    };
    let mut bad = true;
    let mut v = base; v.magic[0] ^= 1; bad &= unsafe { PluginPeripheral::from_vtable(v, &[]) }.is_err();
    let mut v = base; v.abi_version = 99; bad &= unsafe { PluginPeripheral::from_vtable(v, &[]) }.is_err();
    let mut v = base; v.create = None; bad &= unsafe { PluginPeripheral::from_vtable(v, &[]) }.is_err();
    let mut v = base; v.destroy = None; bad &= unsafe { PluginPeripheral::from_vtable(v, &[]) }.is_err();
    let mut v = base; v.name = core::ptr::null(); bad &= unsafe { PluginPeripheral::from_vtable(v, &[]) }.is_err();
    r.check("plugin", "reject_malformed_vtable", bad, "");

    let mut vp = base; vp.mmio_read = Some(panic_read); vp.destroy = Some(panic_destroy); vp.snapshot_len = Some(slen_stub);
    let mut p = unsafe { PluginPeripheral::from_vtable(vp, &[]) }.unwrap();
    let txn = BusTxn::cpu(ChipId(0), 0, 4, AK::Read, SS::NonSecure, 1);
    let caught = matches!(p.read(0, &txn, &mut [0u8; 4]), Err(BusError::PluginPanic { .. })) && !p.ttd_supported() && p.snapshot().is_err();
    drop(p);
    r.check("plugin", "panic_caught_and_null_snap_ttd_false", caught, "");

    if let Some(gs) = Some(plugin_dir.join("good_plugin.so")).filter(|p| p.is_file()) {
        let mut dp = unsafe { load_dynamic_plugin(&gs, &0xCAFE_BABEu32.to_le_bytes()) }.unwrap();
        let sn = dp.snapshot().unwrap(); dp.write(0, &txn, &0x1111_2222u32.to_le_bytes()).unwrap();
        dp.restore(&sn).unwrap(); let mut b = [0u8; 4]; dp.read(0, &txn, &mut b).unwrap();
        r.check("plugin", "dynamic_c_so_roundtrip", dp.ttd_supported() && u32::from_le_bytes(b) == 0xCAFE_BABE, "");
    }
    if let Some(ns) = Some(plugin_dir.join("null_plugin.so")).filter(|p| p.is_file()) {
        r.check("plugin", "dynamic_c_so_null_rejected", unsafe { load_dynamic_plugin(&ns, &[]) }.is_err(), "");
    }
}

fn test_wp_and_straddle(r: &mut Runner, x86: &Arc<CompiledIsa>) {
    let mut c = Chip::new(ChipConfig::new(ChipId(0), "x"), Arc::clone(x86) as _).unwrap();
    c.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT).unwrap();
    c.map_peripheral(0x2000, Box::new(Pl011Uart::new("u", None))).unwrap();
    let mut fw = BusFirewall::new(FirewallPolicy::DefaultDeny);
    fw.add_rule(FirewallRule { name: "sec".into(), start: 0x2000, size: 0x1000, allowed_states: BTreeSet::from([SS::Secure]), allowed_initiators: BTreeSet::new(), perms: AccessPerms::RW, action: FirewallAction::Allow, ..Default::default() });
    c.bus_mut().set_firewall(Some(fw));
    c.add_watchpoint(0x1FFC, 8, true, true).unwrap(); c.remove_watchpoint(0x1FFC).unwrap();
    c.load_bytes(0x1000, &unhex("c704250020000041000000f4")).unwrap();
    let sp = c.default_space(); c.emu_mut().set_pc(Address::new(sp, 0x1000));
    let ex = c.run_instructions(10).unwrap();
    r.check("chip", "remove_wp_no_mmio_bypass", matches!(ex, SysExit::TrustViolation { .. }), format!("{ex:?}"));

    let mut c2 = Chip::new(ChipConfig::new(ChipId(0), "x2"), Arc::clone(x86) as _).unwrap();
    c2.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT).unwrap();
    c2.map_peripheral(0x2000, Box::new(Pl011Uart::new("u", None))).unwrap();
    c2.load_bytes(0x1000, &unhex("48b8424242424141414148890425fc1f0000f4")).unwrap();
    c2.emu_mut().set_pc(Address::new(sp, 0x1000));
    let ex2 = c2.run_instructions(10).unwrap();
    let tx2 = c2.bus().device_as::<Pl011Uart>(0x2000).unwrap().tx_bytes().to_vec();
    r.check("chip", "mmio_straddle_no_silent_drop", matches!(ex2, SysExit::BusFault { .. }) || !tx2.is_empty(), format!("exit={ex2:?} tx={tx2:?}"));

    let mut c3 = Chip::new(ChipConfig::new(ChipId(0), "x3"), Arc::clone(x86) as _).unwrap();
    c3.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT).unwrap();
    c3.add_watchpoint(0x2000, 8, false, true).unwrap(); c3.add_watchpoint(0x2004, 8, false, true).unwrap();
    c3.remove_watchpoint(0x2000).unwrap();
    c3.load_bytes(0x1000, &unhex("c704250420000041000000f4")).unwrap();
    c3.emu_mut().set_pc(Address::new(sp, 0x1000));
    let ex3 = c3.run_instructions(10).unwrap();
    r.check("chip", "remove_wp_preserves_other_wp", matches!(ex3, SysExit::EmuExit { exit: gndli_emu::EmuExit::Watchpoint { .. }, .. }), format!("{ex3:?}"));
}

fn test_gdb(r: &mut Runner, isas: &Isas, xml_dir: &Path) {
    fs::create_dir_all(xml_dir).unwrap();
    for (name, isa) in [("x86_64", &isas.x86), ("aarch64", &isas.a64), ("arm", &isas.arm), ("riscv64", &isas.rv64)] {
        let xml = synthesize_target_xml(isa.info());
        let ok = roxmltree::Document::parse(&xml).is_ok_and(|d| d.descendants().filter(|n| n.has_tag_name("reg")).count() >= 10);
        fs::write(xml_dir.join(format!("{name}.xml")), &xml).unwrap();
        r.check("gdb", &format!("target_xml_{name}"), ok, "");
    }
    let code = unhex("48c7c0010000004883c0024883c0044883c008f4");
    let mut m = Machine::new();
    let mut c = Chip::new(ChipConfig::new(ChipId(0), "x"), Arc::clone(&isas.x86) as _).unwrap();
    let sp = c.default_space();
    c.map_ram(0x1_0000, 0x4000, PagePerm::RWX | PagePerm::INIT).unwrap();
    c.load_bytes(0x1_0000, &code).unwrap(); c.emu_mut().set_pc(Address::new(sp, 0x1_0000));
    m.add_chip(c).unwrap();
    let mut srv = GdbServer::new(&mut m); let mut conn = InMemoryConnection::new();
    let mut pkts: Vec<Vec<u8>> = vec![
        b"$g#00".to_vec(), b"$g#zz".to_vec(), b"$".to_vec(), b"$g#6".to_vec(), b"$#00".to_vec(),
        frame_packet(b""), frame_packet(b"m0,ffffffffffffffff"), frame_packet(b"mffffffffffffffff,10"),
        frame_packet(b"M0,ffffffffffffffff:00"), frame_packet(b"M10000,4:ab"), frame_packet(b"pffffffffffffffff"),
        frame_packet(b"Z9,10000,4"), frame_packet(b"Z2,10000,ffffffffffffffff"), frame_packet(b"\x00\xff\xfe"),
    ];
    let mut rle = b"$A".to_vec(); for _ in 0..20_000 { rle.extend_from_slice(b"*~"); }
    rle.extend_from_slice(format!("#{:02x}", rsp_checksum(&rle[1..])).as_bytes()); pkts.push(rle);
    let mut seed = 0x1234_5678_9abc_def0u64;
    for _ in 0..256 {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        let len = (seed % 128) as usize; let mut p = Vec::with_capacity(len);
        for _ in 0..len { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); p.push((seed >> 33) as u8); }
        pkts.push(p);
    }
    let no_panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for p in &pkts { conn.push_raw(p); let _ = srv.process_available(&mut conn); let _ = conn.take_output(); }
    })).is_ok();
    r.check("gdb", "rsp_fuzz_no_panic", no_panic, "");

    let mut m2 = Machine::new();
    let mut c2 = Chip::new(ChipConfig::new(ChipId(0), "x"), Arc::clone(&isas.x86) as _).unwrap();
    c2.map_ram(0x1_0000, 0x4000, PagePerm::RWX | PagePerm::INIT).unwrap();
    c2.load_bytes(0x1_0000, &code).unwrap(); c2.emu_mut().set_pc(Address::new(sp, 0x1_0000));
    m2.add_chip(c2).unwrap();
    let mut s2 = GdbServer::new(&mut m2); s2.enable_ttd(ChipId(0), 1).unwrap();
    let mut cn2 = InMemoryConnection::new();
    for _ in 0..4 { cn2.push_packet(b"s"); cn2.push_packet(b"p10"); }
    s2.process_available(&mut cn2).unwrap(); let fwd = cn2.take_response_packets();
    for p in [&b"bs"[..], b"p10", b"bc", b"p10", b"bs"] { cn2.push_packet(p); }
    s2.process_available(&mut cn2).unwrap(); let rev = cn2.take_response_packets();
    r.check("gdb", "reverse_step_and_continue",
        fwd.get(7) != fwd.get(5) && rev.get(1) == fwd.get(5)
        && rev.get(2).is_some_and(|s| s.contains("replaylog:begin"))
        && rev.get(3).map(String::as_str) == Some("0000010000000000")
        && rev.get(4).is_some_and(|s| s.contains("replaylog:begin")), "");
}

const A64_HEX: &str = "0120a1d2220200104014403860000034200000b9fdffff170300a1d20000a152600001b90440a1d2800c8052801000b920008052801400b97f2003d5834602d4000020d40000001448454c4c4f20414152434836340a00";
const RV64_HEX: &str = "b7020010170300001303a3018343030063860300238072000503cdbf029048454c4c4f20525636340a000100";
const DA64_HEX: &str = "0100a1d200208052200401b90200aad2e0c889528088a972400000b90322a1d220008052600c00b9601040b9600000357f2003d5fdffff17601000b90420a1d240404039800000b940444039800000b940484039800000b9404c4039800000b9000020d400000014";
const DRV_HEX: &str = "b70210103703005083a3020163960300730050106ff05fff23a87200034e0300134e0e022308c301034e1300134e0e02a308c301034e2300134e0e022309c301034e3300134e0e02a309c301930e100023a6d201730010006ff0dfff";

fn make_dual(isas: &Isas) -> Machine {
    let mut m = dual_chip_soc(Arc::clone(&isas.a64) as _, Arc::clone(&isas.rv64) as _).unwrap();
    m.chip_mut(dual_chip_map::AP_CHIP).unwrap().load_bytes(aarch64_virt_map::RAM_BASE, &unhex(DA64_HEX)).unwrap();
    m.chip_mut(dual_chip_map::COPROC_CHIP).unwrap().load_bytes(riscv64_virt_map::RAM_BASE, &unhex(DRV_HEX)).unwrap();
    m
}

fn finish_dual(m: &mut Machine) -> (u128, String, [u8; 32], usize, bool) {
    for _ in 0..40 {
        match m.run_quanta(1).unwrap().exit {
            SysExit::Breakpoint { chip, .. } => m.chip_mut(chip).unwrap().set_halted(true),
            SysExit::Halted => break,
            _ => {}
        }
    }
    let tx = read_pl011_tx(m, dual_chip_map::AP_CHIP, aarch64_virt_map::UART_BASE).unwrap();
    let tr = m.chip(dual_chip_map::AP_CHIP).unwrap().bus().device_as::<IpcMailbox>(dual_chip_map::AP_MAILBOX_BASE).unwrap().trace().unwrap().len();
    (m.time().now().as_ps(), tx, m.state_digest(), tr, m.fidelity_report().valid_for_memory_corruption_poc())
}

fn test_boards(r: &mut Runner, isas: &Isas, det_runs: usize) {
    let mut am = aarch64_virt(Arc::clone(&isas.a64) as _).unwrap();
    am.chip_mut(ChipId(0)).unwrap().load_bytes(aarch64_virt_map::RAM_BASE, &unhex(A64_HEX)).unwrap();
    let _ = am.run_quanta(20).unwrap();
    let atx = read_pl011_tx(&am, ChipId(0), aarch64_virt_map::UART_BASE).unwrap();
    let ae = am.chip(ChipId(0)).unwrap().el3().unwrap();
    r.check("boards", "aarch64_virt_uart_timer_smc", atx == "HELLO AARCH64\n" && ae.current_el == ExceptionLevel::El3 && ae.security == SS::Root, format!("tx={atx:?}"));

    let mut rm = riscv64_virt(Arc::clone(&isas.rv64) as _).unwrap();
    rm.chip_mut(ChipId(0)).unwrap().load_bytes(riscv64_virt_map::RAM_BASE, &unhex(RV64_HEX)).unwrap();
    let _ = rm.run_quanta(10).unwrap();
    let rtx = read_uart16550_tx(&rm, ChipId(0), riscv64_virt_map::UART_BASE).unwrap();
    r.check("boards", "riscv64_virt_uart", rtx == "HELLO RV64\n", format!("tx={rtx:?}"));

    let runs: Vec<_> = (0..det_runs.max(2)).map(|_| { let mut m = make_dual(isas); finish_dual(&mut m) }).collect();
    r.check("boards", "dual_chip_multi_run_deterministic", runs.iter().all(|x| x == &runs[0]) && runs[0].1 == "gndl" && runs[0].4, format!("runs={} tx={:?}", runs.len(), runs[0].1));

    let mut dm = make_dual(isas); let mut sent = false;
    for _ in 0..50 {
        let _ = dm.step_chip(dual_chip_map::AP_CHIP, 1).unwrap();
        if dm.chip(dual_chip_map::COPROC_CHIP).unwrap().bus().device_as::<IpcMailbox>(dual_chip_map::COPROC_MAILBOX_BASE).unwrap().local_doorbell().unwrap() != 0 { sent = true; break; }
    }
    let cp_ic = dm.chip(dual_chip_map::COPROC_CHIP).unwrap().emu().icount();
    let sn = dm.snapshot().unwrap(); let ra = finish_dual(&mut dm); dm.restore(&sn).unwrap(); let rb = finish_dual(&mut dm);
    r.check("boards", "dual_chip_midflight_snapshot_bitexact", sent && cp_ic == 0 && ra == rb && ra.1 == "gndl", "");
}

fn test_snap_latency(r: &mut Runner, a64: &Arc<CompiledIsa>, iters: usize) {
    let n = iters.max(10);
    let mut m = aarch64_virt_with_ram(Arc::clone(a64) as _, 64 * 1024 * 1024).unwrap();
    for i in 0..16u64 { m.chip_mut(ChipId(0)).unwrap().load_bytes(aarch64_virt_map::RAM_BASE + i * 4 * 1024 * 1024, &[0x11,0x22,0x33,0x44]).unwrap(); }
    let base = m.snapshot().unwrap(); let (mut sn, mut rs) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n as u64 {
        for p in 0..4u64 { m.chip_mut(ChipId(0)).unwrap().load_bytes(aarch64_virt_map::RAM_BASE + ((i + p) % 16) * 4096, &i.to_le_bytes()).unwrap(); }
        let t0 = Instant::now(); let s = m.snapshot().unwrap(); sn.push(t0.elapsed().as_nanos() as u64);
        let t1 = Instant::now(); m.restore(&base).unwrap(); rs.push(t1.elapsed().as_nanos() as u64); drop(s);
    }
    let mut chk = [0u8; 4]; m.chip_mut(ChipId(0)).unwrap().read_ram(aarch64_virt_map::RAM_BASE, &mut chk).unwrap();
    sn.sort_unstable(); rs.sort_unstable();
    let (ms, mr) = (sn[n / 2] as f64 / 1000.0, rs[n / 2] as f64 / 1000.0);
    r.metric("machine_64m_snap_med_us", serde_json::json!((ms * 100.0).round() / 100.0));
    r.metric("machine_64m_restore_med_us", serde_json::json!((mr * 100.0).round() / 100.0));
    r.check("latency", "machine_64m_snap_restore_lt_1ms", ms < 1000.0 && mr < 1000.0 && chk == [0x11,0x22,0x33,0x44], format!("snap={ms:.2}us restore={mr:.2}us"));
}

fn test_fuzz(r: &mut Runner, x86: &Arc<CompiledIsa>, iters: usize) {
    let crackme = unhex("c78700010000bebafeca48b844443333222211114883fe0672308b073d4c444e47752749c7c0010000000fb74f0481f937130000751449c7c00200000048b80000adde00000000c60001f4");
    let mut emu = Emulator::from_compiled_isa(Arc::clone(x86)); let sp = emu.isa_info().default_space;
    emu.mmu_mut().map_range(Address::new(sp, 0x1_0000), 0x2000, PagePerm::RWX | PagePerm::INIT).unwrap();
    emu.mmu_mut().map_range(Address::new(sp, 0x2_0000), 0x2000, PagePerm::RW | PagePerm::INIT).unwrap();
    emu.mmu_mut().write_bytes(Address::new(sp, 0x1_0000), &crackme).unwrap();
    emu.mmu_mut().write_bytes(Address::new(sp, 0x2_0100), &0x7777_8888u32.to_le_bytes()).unwrap();
    emu.set_reg("RDI", 0x2_0000).unwrap(); emu.set_reg("RAX", 0x99).unwrap(); emu.set_pc(Address::new(sp, 0x1_0000));
    let mut drv = FuzzDriver::from_emulator(&mut emu, InputTarget::Memory { addr: 0x2_0000, max_len: 64, len_reg: Some("RSI".into()), zero_terminate: false }, 10_000, 65_536, 1024);
    let r0 = drv.run_one(&mut emu, b"AAAAAA").unwrap(); let u0 = drv.stats().unique_edges;
    let mut can = [0u8; 4]; emu.mmu_mut().read_bytes(Address::new(sp, 0x2_0100), &mut can).unwrap();
    r.check("fuzz", "restore_isolates_ram_regs", u32::from_le_bytes(can) == 0x7777_8888 && emu.get_reg("RAX").unwrap() == 0x99, "");
    let r1 = drv.run_one(&mut emu, b"LDNG\x00\x00").unwrap(); let u1 = drv.stats().unique_edges;
    let cmp_ok = drv.last_cmplog().iter().any(|c| c.lhs == 0x474e444c || c.rhs == 0x474e444c)
        && drv.last_cmplog().iter().any(|c| c.lhs == 0x1337 || c.rhs == 0x1337);
    let r2 = drv.run_one(&mut emu, b"LDNG\x37\x13").unwrap(); let u2 = drv.stats().unique_edges;
    r.check("fuzz", "edges_strictly_increase", r1.edges_hit > r0.edges_hit && u1 > u0 && u2 > u1, format!("u=({u0},{u1},{u2})"));
    r.check("fuzz", "cmplog_captures_consts", cmp_ok, "");
    r.check("fuzz", "crash_outcome", matches!(r2.outcome, FuzzOutcome::Crash { .. } | FuzzOutcome::Sanitizer { .. }), format!("{:?}", r2.outcome));
    let n = iters.max(10); let mut ts = Vec::with_capacity(n);
    for _ in 0..n { ts.push(drv.run_one(&mut emu, b"LDNG\x00\x00").unwrap().restore_ns); }
    ts.sort_unstable(); let med = ts[n / 2] as f64 / 1000.0;
    r.metric("fuzz_restore_med_us", serde_json::json!((med * 100.0).round() / 100.0));
    r.check("fuzz", "restore_lt_1ms", med < 1000.0, format!("med={med:.2}us"));

    let mut et = Emulator::from_compiled_isa(Arc::clone(x86));
    et.mmu_mut().map_range(Address::new(sp, 0x1_0000), 0x1000, PagePerm::RWX | PagePerm::INIT).unwrap();
    et.mmu_mut().write_bytes(Address::new(sp, 0x1_0000), &unhex("4883c001ebfa")).unwrap();
    et.set_pc(Address::new(sp, 0x1_0000));
    let mut dt = FuzzDriver::from_emulator(&mut et, InputTarget::Register("RDI".into()), 200, 1024, 64);
    r.check("fuzz", "timeout_outcome", dt.run_one(&mut et, b"x").unwrap().outcome == FuzzOutcome::Timeout, "");
}
"""


def resolve_sleigh_dir(explicit: Path | None, offline: bool) -> Path | None:
    if offline:
        return None
    if explicit is not None:
        resolved = explicit.resolve()
        if not resolved.is_dir():
            raise SystemExit(f"[t3_sys] error: --sleigh-dir does not exist: {resolved}")
        return resolved
    env_dir = os.environ.get("GONDELI_SLEIGH_DIR")
    if env_dir:
        resolved = Path(env_dir).resolve()
        if not resolved.is_dir():
            raise SystemExit(f"[t3_sys] error: GONDELI_SLEIGH_DIR does not exist: {resolved}")
        return resolved
    raise SystemExit("[t3_sys] error: set --sleigh-dir, GONDELI_SLEIGH_DIR, or pass --offline")


def build_c_plugins(plugin_dir: Path) -> bool:
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc or sys.platform == "win32":
        return False
    plugin_dir.mkdir(parents=True, exist_ok=True)
    for stem, src in [("good_plugin", GOOD_C_PLUGIN), ("null_plugin", NULL_C_PLUGIN)]:
        c_file = plugin_dir / f"{stem}.c"
        c_file.write_text(src, encoding="utf-8")
        subprocess.run([cc, "-shared", "-fPIC", "-O2", str(c_file), "-o", str(plugin_dir / f"{stem}.so")], check=True)
    return True


def validate_target_xml_python(xml_dir: Path) -> list[dict[str, object]]:
    checks: list[dict[str, object]] = []
    if not xml_dir.is_dir():
        return checks
    for p in sorted(xml_dir.glob("*.xml")):
        try:
            root = ET.parse(p).getroot()
            regs = root.findall(".//reg")
            names = [r.attrib["name"] for r in regs]
            ok = root.tag == "target" and len(regs) >= 10 and len(names) == len(set(names)) and all(int(r.attrib["bitsize"]) > 0 for r in regs)
            detail = f"regs={len(regs)} arch={root.findtext('architecture')}"
        except (ET.ParseError, KeyError, ValueError) as exc:
            ok, detail = False, str(exc)
        checks.append({"group": "gdb_py_xml", "name": f"et_{p.stem}", "ok": ok, "detail": detail})
    return checks


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="T3 system conformance runner for gndli-system.")
    ap.add_argument("--sleigh-dir", type=Path, default=None, help="Path to SLEIGH Processors directory.")
    ap.add_argument("--isa-cache-dir", type=Path, default=None, help="Directory for cached .gndli-isa files.")
    ap.add_argument("--target-dir", type=Path, default=None, help="Cargo target directory.")
    ap.add_argument("--snap-iters", type=int, default=1000, help="Snapshot/restore benchmark iterations.")
    ap.add_argument("--runs", type=int, default=5, help="Independent dual-chip determinism runs.")
    ap.add_argument("--offline", action="store_true", help="Skip SLEIGH/bare-metal checks.")
    ap.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to path.")
    args = ap.parse_args(argv)

    sleigh_dir = resolve_sleigh_dir(args.sleigh_dir, args.offline)

    with tempfile.TemporaryDirectory(prefix="gndli-t3-sys-") as td:
        tdp = Path(td)
        plugin_dir, xml_dir, crate_dir = tdp / "plugins", tdp / "xml", tdp / "runner"
        built_c = build_c_plugins(plugin_dir)
        (crate_dir / "src").mkdir(parents=True)
        (crate_dir / "Cargo.toml").write_text(
            f"""[package]
name = "gndli-t3-sys-runner"
version = "0.1.0"
edition = "2024"
[workspace]
[dependencies]
gndli-core = {{ path = "{(repo / 'crates/gndli-core').as_posix()}" }}
gndli-sleigh = {{ path = "{(repo / 'crates/gndli-sleigh').as_posix()}" }}
gndli-emu = {{ path = "{(repo / 'crates/gndli-emu').as_posix()}" }}
gndli-jit = {{ path = "{(repo / 'crates/gndli-jit').as_posix()}" }}
gndli-system = {{ path = "{(repo / 'crates/gndli-system').as_posix()}", features = ["gdb", "jit", "dynamic-plugins"] }}
roxmltree = "0.21"
serde = {{ version = "1", features = ["derive"] }}
serde_json = "1"
[patch.crates-io]
wazabin-sleigh = {{ path = "{(repo / 'third_party/wazabin-sleigh').as_posix()}" }}
""",
            encoding="utf-8",
        )
        lock = repo / "Cargo.lock"
        if lock.is_file():
            shutil.copy2(lock, crate_dir / "Cargo.lock")
        (crate_dir / "src" / "main.rs").write_text(RUST_MAIN, encoding="utf-8")
        (crate_dir / "src" / "mmu.rs").write_text(RUST_MMU, encoding="utf-8")
        (crate_dir / "src" / "sys.rs").write_text(RUST_SYS, encoding="utf-8")

        target_dir = args.target_dir or (
            Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else tdp / "target"
        )
        cache_dir = args.isa_cache_dir or (tdp / "isa_cache")
        out_json = tdp / "report.json"
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target_dir)
        subprocess.run(
            [
                "cargo", "run", "--release", "--quiet",
                "--manifest-path", str(crate_dir / "Cargo.toml"), "--",
                str(sleigh_dir) if sleigh_dir is not None else "NONE",
                str(cache_dir), str(plugin_dir), str(xml_dir),
                str(args.snap_iters), str(args.runs), str(out_json),
            ],
            env=env, check=True,
        )
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        if sleigh_dir is not None:
            py_checks = validate_target_xml_python(xml_dir)
            rep["checks"].extend(py_checks)
            rep["passed"] += sum(1 for c in py_checks if c["ok"])
            rep["failed"] += sum(1 for c in py_checks if not c["ok"])
            rep["total"] += len(py_checks)
        rep["c_plugins_built"] = built_c

        for row in rep["checks"]:
            tag = "PASS" if row["ok"] else "FAIL"
            suffix = f" ({row['detail']})" if row["detail"] else ""
            print(f"[{tag}] {row['group']}::{row['name']}{suffix}")
        print(
            f"\n[t3_sys] {rep['passed']}/{rep['total']} PASS, {rep['failed']} FAIL "
            f"| peak_rss={rep['peak_rss_mib']:.1f} MiB | metrics={rep['metrics']}"
        )
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0 if rep["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
