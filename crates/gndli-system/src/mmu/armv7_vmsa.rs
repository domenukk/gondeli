//! Clean-room ARMv7-A short-descriptor 2-level VMSA MMU (`SCTLR`/`TTBR0`/`TTBR1`/`TTBCR`/`DACR`).
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap` TLB), and
//! supports `1 MiB` sections, `16 MiB` supersections, `64 KiB` large pages, and `4 KiB` small
//! pages with `DACR` domain checks and `tlbi_va_span` hugepage eviction reporting.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::fast_tlb::FastTlbCache;
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::AccessKind;

const PAGE_4K: u64 = 0x1000;
const PAGE_64K: u64 = 0x1_0000;
const SECTION_1M: u64 = 0x10_0000;
const SUPERSECTION_16M: u64 = 0x100_0000;

/// `SCTLR.M` (MMU enable, bit 0).
pub const ARM_SCTLR_M: u32 = 1 << 0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Armv7TlbEntry {
    va_base: u64,
    pa_base: u64,
    page_size: u64,
    domain: u8,
    ap: u8,
    apx: bool,
    xn: bool,
    global: bool,
    asid: u8,
}

/// ARMv7-A short-descriptor 2-level MMU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Armv7Mmu {
    /// System Control Register (`CP15 c1, 0, c0, 0`).
    pub sctlr: u32,
    /// Translation Table Base Register 0 (`CP15 c2, 0, c0, 0`).
    pub ttbr0: u32,
    /// Translation Table Base Register 1 (`CP15 c2, 0, c0, 1`).
    pub ttbr1: u32,
    /// Translation Table Base Control Register (`CP15 c2, 0, c0, 2`).
    pub ttbcr: u32,
    /// Domain Access Control Register (`CP15 c3, 0, c0, 0`).
    pub dacr: u32,
    /// Context ID Register (`CP15 c13, 0, c0, 1`; low 8 bits = ASID).
    pub contextidr: u32,
    tlb: BTreeMap<(u8, u64), Armv7TlbEntry>,
    #[serde(skip)]
    fast_tlb: FastTlbCache<Armv7TlbEntry>,
}

impl Armv7Mmu {
    /// Create a reset ARMv7 short-descriptor MMU with translation disabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fast_tlb: FastTlbCache::new(),
            ..Self::default()
        }
    }

    /// Return `true` when `SCTLR.M` is set.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.sctlr & ARM_SCTLR_M) != 0
    }

    /// Active 8-bit ASID from `CONTEXTIDR[7:0]`.
    #[must_use]
    pub const fn asid(&self) -> u8 {
        (self.contextidr & 0xff) as u8
    }

    /// Invalidate all TLB entries (`TLBIALL`).
    pub fn tlbi_all(&mut self) {
        self.tlb.clear();
        self.fast_tlb.clear_all();
    }

    /// Invalidate non-global TLB entries tagged with `asid` (`TLBIASID`).
    pub fn tlbi_asid(&mut self, asid: u8) {
        self.tlb.retain(|_, e| e.global || e.asid != asid);
        self.fast_tlb.retain(|e| e.global || e.asid != asid);
    }

    /// Invalidate all TLB entries covering `va` (masked to 32 bits).
    pub fn tlbi_va(&mut self, va: u64) {
        let _span = self.tlbi_va_span(va);
    }

    /// Invalidate all TLB entries covering `va` and return the largest evicted
    /// `(va_base, page_size)` span so callers can flush all sibling `4 KiB` sub-pages.
    pub fn tlbi_va_span(&mut self, va: u64) -> Option<(u64, u64)> {
        let v = va & 0xffff_ffff;
        let mut evicted: Option<(u64, u64)> = None;
        self.tlb.retain(|_, e| {
            if v >= e.va_base && v - e.va_base < e.page_size {
                if evicted.is_none_or(|(_, sz)| e.page_size > sz) {
                    evicted = Some((e.va_base, e.page_size));
                }
                false
            } else {
                true
            }
        });
        self.fast_tlb.invalidate_va(v);
        evicted
    }

    fn read_u32(
        mem: &mut dyn PhysMem,
        pa: u64,
        va: u64,
        level: u8,
    ) -> Result<u32, TranslationFault> {
        let mut buf = [0u8; 4];
        mem.read_phys(pa, &mut buf).map_err(|msg| {
            TranslationFault::s1(va, TranslationFaultKind::ExternalAbort, level, msg)
        })?;
        Ok(u32::from_le_bytes(buf))
    }

    fn lookup_tlb(&mut self, va: u64) -> Option<Armv7TlbEntry> {
        let asid = self.asid();
        let cur_ctx = u64::from(asid);
        let glob_ctx = u64::MAX;
        if let Some(hit) = self.fast_tlb.lookup(va, cur_ctx, glob_ctx) {
            return Some(hit);
        }
        if self.fast_tlb.is_complete() || self.tlb.is_empty() {
            return None;
        }
        for key_asid in [asid, 0] {
            for shift in [12u32, 16, 20, 24] {
                let base_vpn = (va & !((1u64 << shift) - 1)) >> 12;
                if let Some(&e) = self.tlb.get(&(key_asid, base_vpn))
                    && (e.global || e.asid == asid)
                    && e.page_size == (1u64 << shift)
                {
                    let ctx = if e.global {
                        glob_ctx
                    } else {
                        u64::from(e.asid)
                    };
                    self.fast_tlb.insert(e.va_base, e.page_size, ctx, e);
                    return Some(e);
                }
            }
        }
        None
    }

    fn check_perms(
        &self,
        req: TranslateRequest,
        e: &Armv7TlbEntry,
    ) -> Result<TranslationResult, TranslationFault> {
        let dom_bits = (self.dacr >> (u32::from(e.domain) * 2)) & 0b11;
        let (r, w, x) = match dom_bits {
            0b11 => (true, true, true), // Manager domain: bypasses AP/XN checks.
            0b01 => {
                // Client domain: apply ARMv7 AP[2] (apx) + AP[1:0] table.
                let priv_mode = req.priv_level >= 1;
                let (pr, pw, ur, uw) = match (e.apx, e.ap & 0b11) {
                    (false, 0b00) => (false, false, false, false),
                    (false, 0b01) => (true, true, false, false),
                    (false, 0b10) => (true, true, true, false),
                    (false, 0b11) => (true, true, true, true),
                    (true, 0b01) => (true, false, false, false),
                    (true, 0b10) | (true, 0b11) => (true, false, true, false),
                    _ => (false, false, false, false),
                };
                if priv_mode {
                    (pr, pw, pr && !e.xn)
                } else {
                    (ur, uw, ur && !e.xn)
                }
            }
            _ => {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    format!("ARMv7 domain {} fault", e.domain),
                ));
            }
        };
        let allowed = match req.kind {
            AccessKind::Read | AccessKind::DmaRead => r,
            AccessKind::Write | AccessKind::DmaWrite => w,
            AccessKind::Exec => x,
        };
        if !allowed {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::PermissionDenied,
                1,
                format!("ARMv7 permission denied for {:?}", req.kind),
            ));
        }
        let mut perms = TranslationPerms::empty();
        if r {
            perms |= TranslationPerms::READ;
        }
        if w {
            perms |= TranslationPerms::WRITE;
        }
        if x {
            perms |= TranslationPerms::EXEC;
        }
        if e.ap >= 0b10 {
            perms |= TranslationPerms::USER;
        }
        if e.global {
            perms |= TranslationPerms::GLOBAL;
        }
        let va32 = req.vaddr & 0xffff_ffff;
        Ok(TranslationResult {
            paddr: e.pa_base | (va32 & (e.page_size - 1)),
            perms,
            security: req.security,
            page_size: e.page_size,
            global: e.global,
        })
    }
}

impl AddressTranslator for Armv7Mmu {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        let va32 = req.vaddr & 0xffff_ffff;
        if !self.is_enabled() {
            return Ok(TranslationResult {
                paddr: va32,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: PAGE_4K,
                global: true,
            });
        }
        if let Some(entry) = self.lookup_tlb(va32) {
            return self.check_perms(req, &entry);
        }
        let n = self.ttbcr & 0x7;
        let use_ttbr1 = n != 0 && (va32 >> (32 - n)) != 0;
        let l1_base = if use_ttbr1 {
            u64::from(self.ttbr1 & !0x3fff)
        } else {
            let mask = !((1u32 << (14 - n)) - 1);
            u64::from(self.ttbr0 & mask)
        };
        let l1_idx = (va32 >> 20) & ((1u64 << (12 - if use_ttbr1 { 0 } else { n })) - 1);
        let l1_desc = Self::read_u32(mem, l1_base | (l1_idx << 2), va32, 1)?;
        let asid = self.asid();
        let entry = match l1_desc & 0b11 {
            0b10 => {
                // Section (1 MiB) or Supersection (16 MiB).
                let is_super = (l1_desc & (1 << 18)) != 0;
                let (page_size, va_base, pa_base, domain) = if is_super {
                    let ext_lo = u64::from((l1_desc >> 20) & 0xf) << 32;
                    let ext_hi = u64::from((l1_desc >> 5) & 0xf) << 36;
                    let base = u64::from(l1_desc & 0xff00_0000) | ext_lo | ext_hi;
                    (SUPERSECTION_16M, va32 & !(SUPERSECTION_16M - 1), base, 0u8)
                } else {
                    (
                        SECTION_1M,
                        va32 & !(SECTION_1M - 1),
                        u64::from(l1_desc & 0xfff0_0000),
                        ((l1_desc >> 5) & 0xf) as u8,
                    )
                };
                Armv7TlbEntry {
                    va_base,
                    pa_base,
                    page_size,
                    domain,
                    ap: ((l1_desc >> 10) & 0b11) as u8,
                    apx: (l1_desc & (1 << 15)) != 0,
                    xn: (l1_desc & (1 << 4)) != 0,
                    global: (l1_desc & (1 << 17)) == 0,
                    asid,
                }
            }
            0b01 => {
                // Page table pointer -> 256-entry L2 table (1 KiB).
                let domain = ((l1_desc >> 5) & 0xf) as u8;
                let l2_base = u64::from(l1_desc & !0x3ff);
                let l2_idx = (va32 >> 12) & 0xff;
                let l2_desc = Self::read_u32(mem, l2_base | (l2_idx << 2), va32, 2)?;
                match l2_desc & 0b11 {
                    0b01 => Armv7TlbEntry {
                        va_base: va32 & !(PAGE_64K - 1),
                        pa_base: u64::from(l2_desc & !0xffff),
                        page_size: PAGE_64K,
                        domain,
                        ap: ((l2_desc >> 4) & 0b11) as u8,
                        apx: (l2_desc & (1 << 9)) != 0,
                        xn: (l2_desc & (1 << 15)) != 0,
                        global: (l2_desc & (1 << 11)) == 0,
                        asid,
                    },
                    0b10 | 0b11 => Armv7TlbEntry {
                        va_base: va32 & !(PAGE_4K - 1),
                        pa_base: u64::from(l2_desc & !0xfff),
                        page_size: PAGE_4K,
                        domain,
                        ap: ((l2_desc >> 4) & 0b11) as u8,
                        apx: (l2_desc & (1 << 9)) != 0,
                        xn: (l2_desc & (1 << 0)) != 0,
                        global: (l2_desc & (1 << 11)) == 0,
                        asid,
                    },
                    _ => {
                        return Err(TranslationFault::s1(
                            va32,
                            TranslationFaultKind::TranslationLevel(2),
                            2,
                            "ARMv7 L2 translation fault",
                        ));
                    }
                }
            }
            _ => {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::TranslationLevel(1),
                    1,
                    "ARMv7 L1 translation fault",
                ));
            }
        };
        let res = self.check_perms(req, &entry)?;
        let key_asid = if entry.global { 0 } else { asid };
        let _prev = self.tlb.insert((key_asid, entry.va_base >> 12), entry);
        let ctx = if entry.global {
            u64::MAX
        } else {
            u64::from(entry.asid)
        };
        self.fast_tlb
            .insert(entry.va_base, entry.page_size, ctx, entry);
        Ok(res)
    }

    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        self.tlbi_va(vpn.0);
    }

    fn invalidate_all(&mut self) {
        self.tlbi_all();
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Behavioral
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|e| e.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in Armv7Mmu snapshot".to_string());
        }
        *self = decoded;
        Ok(())
    }
}
