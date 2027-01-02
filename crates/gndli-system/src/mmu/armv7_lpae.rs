//! Clean-room ARMv7-A LPAE 3-level long-descriptor 40-bit PA MMU.
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic (`BTreeMap` TLB), and
//! supports `TTBCR.EAE`/`T0SZ`/`T1SZ`/`EPD0`/`EPD1`/`A1`, `TTBR0`/`TTBR1` selection, `1 GiB`
//! L1 blocks, `2 MiB` L2 blocks, `4 KiB` L3 pages, `40`-bit output addresses, `MAIR0`/`MAIR1`,
//! hierarchical table attributes (`NSTable`, `APTable`, `XNTable`, `PXNTable`), and leaf
//! attributes (`AF`, `AP[2:1]`, `NS`, `SH`, `AttrIndx`, `PXN`, `XN`, `nG`).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::armv7_vmsa::ARM_SCTLR_M;
use crate::mmu::fast_tlb::{FastTlbCache, lpae_fast_ctx};
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::{AccessKind, SecurityState};

/// `TTBCR.EAE` (Extended Address Enable, bit 31).
pub const ARM_TTBCR_EAE: u32 = 1 << 31;

const TTBCR_EPD0: u32 = 1 << 7;
const TTBCR_A1: u32 = 1 << 22;
const TTBCR_EPD1: u32 = 1 << 23;

const PAGE_4K: u64 = 0x1000;
const BLOCK_2M: u64 = 0x20_0000;
const BLOCK_1G: u64 = 0x4000_0000;
const PA_MASK_40: u64 = 0x0000_00ff_ffff_f000;
const PA_ADDR_40: u64 = 0x0000_00ff_ffff_ffff;

const DESC_VALID: u64 = 1 << 0;
const DESC_TABLE_OR_PAGE: u64 = 1 << 1;
const DESC_NS: u64 = 1 << 5;
const DESC_AF: u64 = 1 << 10;
const DESC_NG: u64 = 1 << 11;
const DESC_PXN: u64 = 1 << 53;
const DESC_XN: u64 = 1 << 54;
const DESC_PXN_TABLE: u64 = 1 << 59;
const DESC_XN_TABLE: u64 = 1 << 60;
const DESC_NS_TABLE: u64 = 1 << 63;

const MAX_TLB_ENTRIES: usize = 65_536;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct LpaeTlbEntry {
    va_base: u64,
    pa_base: u64,
    page_size: u64,
    read_pl1: bool,
    write_pl1: bool,
    exec_pl1: bool,
    read_pl0: bool,
    write_pl0: bool,
    exec_pl0: bool,
    security: SecurityState,
    sh: u8,
    attr_indx: u8,
    global: bool,
    asid: u8,
}

#[derive(Clone, Copy, Debug)]
struct TableSelect {
    ttbr: u64,
    txsz: u32,
}

/// ARMv7-A Large Physical Address Extension (LPAE) 3-level MMU.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Armv7LpaeMmu {
    /// System Control Register (`SCTLR`; bit 0 = MMU enable).
    pub sctlr: u32,
    /// 64-bit Translation Table Base Register 0 (ASID in bits `55:48`, BADDR in `39:x`).
    pub ttbr0: u64,
    /// 64-bit Translation Table Base Register 1 (ASID in bits `55:48`, BADDR in `39:x`).
    pub ttbr1: u64,
    /// Translation Table Base Control Register (long-descriptor format when bit 31 `EAE=1`).
    pub ttbcr: u32,
    /// Memory Attribute Indirection Register 0 (attributes `0..=3`).
    pub mair0: u32,
    /// Memory Attribute Indirection Register 1 (attributes `4..=7`).
    pub mair1: u32,
    /// Context ID Register (`CONTEXTIDR`).
    pub contextidr: u32,
    tlb: BTreeMap<(SecurityState, bool, u8, u64), LpaeTlbEntry>,
    #[serde(skip)]
    fast_tlb: FastTlbCache<LpaeTlbEntry>,
}

impl Armv7LpaeMmu {
    /// Create a reset ARMv7-A LPAE MMU with translation disabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            fast_tlb: FastTlbCache::new(),
            ..Self::default()
        }
    }

    /// Return `true` when `SCTLR.M` (bit 0) is set.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        (self.sctlr & ARM_SCTLR_M) != 0
    }

    /// Return `true` when `TTBCR.EAE` (bit 31) is set.
    #[must_use]
    pub const fn is_lpae_enabled(&self) -> bool {
        (self.ttbcr & ARM_TTBCR_EAE) != 0
    }

    /// Return the active 8-bit ASID from `TTBR0[55:48]` (`TTBCR.A1 == 0`) or `TTBR1[55:48]` (`A1 == 1`).
    #[must_use]
    pub const fn asid(&self) -> u8 {
        if (self.ttbcr & TTBCR_A1) != 0 {
            ((self.ttbr1 >> 48) & 0xff) as u8
        } else {
            ((self.ttbr0 >> 48) & 0xff) as u8
        }
    }

    /// Look up the 8-bit memory attribute for `AttrIndx` (`0..=7`) from `MAIR0`/`MAIR1`.
    #[must_use]
    pub const fn mair_attr(&self, idx: u8) -> u8 {
        let slot = idx & 0x7;
        if slot < 4 {
            ((self.mair0 >> ((slot as u32) * 8)) & 0xff) as u8
        } else {
            ((self.mair1 >> (((slot - 4) as u32) * 8)) & 0xff) as u8
        }
    }

    /// Invalidate all cached TLB entries (including global entries).
    pub fn tlbi_all(&mut self) {
        self.tlb.clear();
        self.fast_tlb.clear_all();
    }

    /// Invalidate all cached TLB entries covering `va` (masked to 32 bits).
    pub fn tlbi_va(&mut self, va: u64) {
        let _span = self.tlbi_va_span(va);
    }

    /// Invalidate all cached TLB entries covering `va` (masked to 32 bits) and return the largest
    /// evicted `(va_base, page_size)` span.
    pub fn tlbi_va_span(&mut self, va: u64) -> Option<(u64, u64)> {
        let v = va & 0xffff_ffff;
        let mut evicted: Option<(u64, u64)> = None;
        self.tlb.retain(|_, entry| {
            if v >= entry.va_base && v - entry.va_base < entry.page_size {
                if evicted.is_none_or(|(_, sz)| entry.page_size > sz) {
                    evicted = Some((entry.va_base, entry.page_size));
                }
                false
            } else {
                true
            }
        });
        self.fast_tlb.invalidate_va(v);
        evicted
    }

    /// Invalidate all non-global cached TLB entries tagged with `asid`.
    pub fn tlbi_asid(&mut self, asid: u8) {
        self.tlb
            .retain(|_, entry| entry.global || entry.asid != asid);
        self.fast_tlb
            .retain(|entry| entry.global || entry.asid != asid);
    }

    fn select_table(&self, va32: u64) -> Result<TableSelect, TranslationFault> {
        let t0sz = self.ttbcr & 0x7;
        let t1sz = (self.ttbcr >> 16) & 0x7;
        let t0_limit = 1u64 << (32 - t0sz);
        if va32 < t0_limit {
            if (self.ttbcr & TTBCR_EPD0) != 0 {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::TranslationLevel(0),
                    0,
                    "LPAE TTBR0 translation walk disabled (EPD0=1)",
                ));
            }
            return Ok(TableSelect {
                ttbr: self.ttbr0,
                txsz: t0sz,
            });
        }
        let t1_base = if t1sz == 0 {
            0
        } else {
            (1u64 << 32) - (1u64 << (32 - t1sz))
        };
        if va32 >= t1_base {
            if (self.ttbcr & TTBCR_EPD1) != 0 {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::TranslationLevel(0),
                    0,
                    "LPAE TTBR1 translation walk disabled (EPD1=1)",
                ));
            }
            return Ok(TableSelect {
                ttbr: self.ttbr1,
                txsz: t1sz,
            });
        }
        Err(TranslationFault::s1(
            va32,
            TranslationFaultKind::NonCanonical,
            0,
            format!("VA {va32:#x} lies outside LPAE T0SZ={t0sz}/T1SZ={t1sz} ranges"),
        ))
    }

    fn lookup_tlb(&mut self, va32: u64, security: SecurityState, asid: u8) -> Option<LpaeTlbEntry> {
        let cur_ctx = lpae_fast_ctx(security, false, asid);
        let glob_ctx = lpae_fast_ctx(security, true, 0);
        if let Some(hit) = self.fast_tlb.lookup(va32, cur_ctx, glob_ctx) {
            return Some(hit);
        }
        if self.fast_tlb.is_complete() || self.tlb.is_empty() {
            return None;
        }
        for (global, key_asid) in [(false, asid), (true, 0)] {
            for shift in [12u32, 21, 30] {
                let page_size = 1u64 << shift;
                let base_vpn = (va32 & !(page_size - 1)) >> 12;
                if let Some(&entry) = self.tlb.get(&(security, global, key_asid, base_vpn))
                    && entry.page_size == page_size
                {
                    let ctx = lpae_fast_ctx(security, entry.global, entry.asid);
                    self.fast_tlb
                        .insert(entry.va_base, entry.page_size, ctx, entry);
                    return Some(entry);
                }
            }
        }
        None
    }

    fn walk(
        &self,
        va32: u64,
        caller_security: SecurityState,
        mem: &mut dyn PhysMem,
    ) -> Result<LpaeTlbEntry, TranslationFault> {
        let sel = self.select_table(va32)?;
        let va_bits = 32 - sel.txsz;
        let start_level: u8 = if sel.txsz <= 1 { 1 } else { 2 };
        let start_shift = level_shift(start_level);
        let first_bits = va_bits - start_shift;
        let table_bytes = 1u64 << (first_bits + 3);
        let mut table_pa = (sel.ttbr & PA_ADDR_40) & !(table_bytes - 1);
        let mut level = start_level;
        let mut ns_table = false;
        let mut ap_table = 0u8;
        let mut xn_table = false;
        let mut pxn_table = false;

        loop {
            let shift = level_shift(level);
            let idx_mask = if level == start_level {
                (1u64 << first_bits) - 1
            } else {
                0x1ff
            };
            let idx = (va32 >> shift) & idx_mask;
            let desc_pa = table_pa.checked_add(idx * 8).ok_or_else(|| {
                TranslationFault::s1(
                    va32,
                    TranslationFaultKind::AddressSize,
                    level,
                    "LPAE descriptor PA overflow",
                )
            })?;
            let desc = mem.read_u64_le(desc_pa).map_err(|msg| {
                TranslationFault::s1(va32, TranslationFaultKind::ExternalAbort, level, msg)
            })?;
            if (desc & DESC_VALID) == 0 {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::TranslationLevel(level),
                    level,
                    format!("invalid LPAE descriptor at level {level}"),
                ));
            }
            let is_table_or_page = (desc & DESC_TABLE_OR_PAGE) != 0;
            if level < 3 && is_table_or_page {
                ns_table |= (desc & DESC_NS_TABLE) != 0;
                ap_table |= ((desc >> 61) & 0b11) as u8;
                xn_table |= (desc & DESC_XN_TABLE) != 0;
                pxn_table |= (desc & DESC_PXN_TABLE) != 0;
                table_pa = desc & PA_MASK_40;
                level += 1;
                continue;
            }
            if level == 3 && !is_table_or_page {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::TranslationLevel(3),
                    3,
                    "reserved LPAE level-3 descriptor (bit 1 clear)",
                ));
            }
            let page_size = level_size(level);
            let raw_pa = desc & PA_MASK_40;
            if (raw_pa & (page_size - 1)) != 0 {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::MisalignedSuperpage,
                    level,
                    format!(
                        "misaligned LPAE level-{level} block output PA {raw_pa:#x} (size {page_size:#x})"
                    ),
                ));
            }
            if (desc & DESC_AF) == 0 {
                return Err(TranslationFault::s1(
                    va32,
                    TranslationFaultKind::AccessFlag,
                    level,
                    "LPAE access flag (AF) clear",
                ));
            }
            return Ok(self.decode_leaf(LeafDecodeArgs {
                va32,
                raw_pa,
                page_size,
                desc,
                ns_table,
                ap_table,
                xn_table,
                pxn_table,
                caller_security,
            }));
        }
    }

    fn decode_leaf(&self, args: LeafDecodeArgs) -> LpaeTlbEntry {
        let ap = ((args.desc >> 6) & 0b11) as u8;
        let (r1, mut w1, mut r0, mut w0) = match ap {
            0b00 => (true, true, false, false),
            0b01 => (true, true, true, true),
            0b10 => (true, false, false, false),
            _ => (true, false, true, false),
        };
        if (args.ap_table & 0b01) != 0 {
            r0 = false;
            w0 = false;
        }
        if (args.ap_table & 0b10) != 0 {
            w1 = false;
            w0 = false;
        }
        let pxn = args.pxn_table || (args.desc & DESC_PXN) != 0;
        let xn = args.xn_table || (args.desc & DESC_XN) != 0;
        let security = if args.ns_table || (args.desc & DESC_NS) != 0 {
            SecurityState::NonSecure
        } else {
            args.caller_security
        };
        let sh = ((args.desc >> 8) & 0b11) as u8;
        let attr_indx = ((args.desc >> 2) & 0x7) as u8;
        LpaeTlbEntry {
            va_base: args.va32 & !(args.page_size - 1),
            pa_base: args.raw_pa,
            page_size: args.page_size,
            read_pl1: r1,
            write_pl1: w1,
            exec_pl1: r1 && !pxn && !xn,
            read_pl0: r0,
            write_pl0: w0,
            exec_pl0: r0 && !xn,
            security,
            sh,
            attr_indx,
            global: (args.desc & DESC_NG) == 0,
            asid: self.asid(),
        }
    }

    fn check_perms(
        req: TranslateRequest,
        va32: u64,
        entry: &LpaeTlbEntry,
    ) -> Result<TranslationResult, TranslationFault> {
        let is_priv = req.priv_level >= 1;
        let (r, w, x) = if is_priv {
            (entry.read_pl1, entry.write_pl1, entry.exec_pl1)
        } else {
            (entry.read_pl0, entry.write_pl0, entry.exec_pl0)
        };
        let allowed = match req.kind {
            AccessKind::Read | AccessKind::DmaRead => r,
            AccessKind::Write | AccessKind::DmaWrite => w,
            AccessKind::Exec => x,
        };
        if !allowed {
            let level = match entry.page_size {
                BLOCK_1G => 1,
                BLOCK_2M => 2,
                _ => 3,
            };
            return Err(TranslationFault::s1(
                va32,
                TranslationFaultKind::PermissionDenied,
                level,
                format!(
                    "LPAE permission denied for {:?} at PL{} (sh={}, attr_indx={})",
                    req.kind, req.priv_level, entry.sh, entry.attr_indx
                ),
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
        if entry.read_pl0 {
            perms |= TranslationPerms::USER;
        }
        if entry.global {
            perms |= TranslationPerms::GLOBAL;
        }
        Ok(TranslationResult {
            paddr: entry.pa_base | (va32 & (entry.page_size - 1)),
            perms,
            security: entry.security,
            page_size: entry.page_size,
            global: entry.global,
        })
    }
}

struct LeafDecodeArgs {
    va32: u64,
    raw_pa: u64,
    page_size: u64,
    desc: u64,
    ns_table: bool,
    ap_table: u8,
    xn_table: bool,
    pxn_table: bool,
    caller_security: SecurityState,
}

const fn level_shift(level: u8) -> u32 {
    match level {
        1 => 30,
        2 => 21,
        _ => 12,
    }
}

const fn level_size(level: u8) -> u64 {
    match level {
        1 => BLOCK_1G,
        2 => BLOCK_2M,
        _ => PAGE_4K,
    }
}

impl AddressTranslator for Armv7LpaeMmu {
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
        if !self.is_lpae_enabled() {
            return Err(TranslationFault::s1(
                va32,
                TranslationFaultKind::Disabled,
                0,
                "ARMv7 LPAE requires TTBCR.EAE (bit 31) to be set",
            ));
        }
        let asid = self.asid();
        if let Some(entry) = self.lookup_tlb(va32, req.security, asid) {
            return Self::check_perms(req, va32, &entry);
        }
        let entry = self.walk(va32, req.security, mem)?;
        let result = Self::check_perms(req, va32, &entry)?;
        if self.tlb.len() >= MAX_TLB_ENTRIES {
            self.tlb.clear();
            self.fast_tlb.clear_all();
        }
        let key_asid = if entry.global { 0 } else { asid };
        let _prev = self.tlb.insert(
            (req.security, entry.global, key_asid, entry.va_base >> 12),
            entry,
        );
        let ctx = lpae_fast_ctx(req.security, entry.global, entry.asid);
        self.fast_tlb
            .insert(entry.va_base, entry.page_size, ctx, entry);
        Ok(result)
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
        postcard::to_allocvec(self).map_err(|err| err.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (decoded, trailing): (Self, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in Armv7LpaeMmu snapshot".to_string());
        }
        if decoded.tlb.len() > MAX_TLB_ENTRIES {
            return Err("Armv7LpaeMmu snapshot TLB exceeds maximum capacity".to_string());
        }
        for entry in decoded.tlb.values() {
            if !matches!(entry.page_size, PAGE_4K | BLOCK_2M | BLOCK_1G) {
                return Err(format!(
                    "invalid page_size {:#x} in Armv7LpaeMmu TLB snapshot",
                    entry.page_size
                ));
            }
        }
        *self = decoded;
        Ok(())
    }
}
