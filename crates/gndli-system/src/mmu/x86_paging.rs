//! Clean-room `x86_64` 4-level and 5-level (`LA57`) paging MMU with TLB cache.
//!
//! Supports `4 KiB`, `2 MiB`, and `1 GiB` mappings, `P/W/U/G/PS/A/D/NX`, canonical
//! address checks (bits `47..=63` for 4-level, `56..=63` for 5-level), reserved-bit
//! enforcement (`NX` with `EFER.NXE=0`, `max_phys_bits..52`, `PS` in PML5E/PML4E,
//! misaligned 2M/1G superpages), `CR0.PG`, `CR0.WP`, `CR4.PAE`, `CR4.PGE`, `CR4.LA57`,
//! `CR4.SMEP`, `CR4.SMAP` (with `RFLAGS.AC`), `invlpg`, and `reload_cr3`.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::fast_tlb::FastTlbCache;
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationFaultKind,
    TranslationPerms, TranslationResult,
};
use crate::trust::AccessKind;

/// `CR0.WP` (bit 16): write-protect supervisor writes to read-only pages.
pub const CR0_WP: u64 = 1 << 16;
/// `CR0.PG` (bit 31): paging enable.
pub const CR0_PG: u64 = 1 << 31;

/// `CR4.PAE` (bit 5): physical address extension (required for IA-32e paging).
pub const CR4_PAE: u64 = 1 << 5;
/// `CR4.PGE` (bit 7): enable global pages preserved across `CR3` reloads.
pub const CR4_PGE: u64 = 1 << 7;
/// `CR4.LA57` (bit 12): enable 5-level paging (57-bit linear addresses).
pub const CR4_LA57: u64 = 1 << 12;
/// `CR4.PCIDE` (bit 17): enable PCID in `CR3[11:0]`.
pub const CR4_PCIDE: u64 = 1 << 17;
/// `CR4.SMEP` (bit 20): supervisor-mode execution prevention on user pages.
pub const CR4_SMEP: u64 = 1 << 20;
/// `CR4.SMAP` (bit 21): supervisor-mode access prevention on user pages when `AC=0`.
pub const CR4_SMAP: u64 = 1 << 21;

/// `IA32_EFER.LME` (bit 8): long mode enable.
pub const EFER_LME: u64 = 1 << 8;
/// `IA32_EFER.NXE` (bit 11): execute-disable bit enable.
pub const EFER_NXE: u64 = 1 << 11;

/// Page-table entry bit `P` (present).
pub const PTE_P: u64 = 1 << 0;
/// Page-table entry bit `W` (writable).
pub const PTE_W: u64 = 1 << 1;
/// Page-table entry bit `U` (user-accessible).
pub const PTE_U: u64 = 1 << 2;
/// Page-table entry bit `A` (accessed).
pub const PTE_A: u64 = 1 << 5;
/// Page-table entry bit `D` (dirty).
pub const PTE_D: u64 = 1 << 6;
/// Page-table entry bit `PS` (page size: 1G in PDPTE, 2M in PDE).
pub const PTE_PS: u64 = 1 << 7;
/// Page-table entry bit `G` (global).
pub const PTE_G: u64 = 1 << 8;
/// Page-table entry bit `NX` (no-execute, bit 63).
pub const PTE_NX: u64 = 1 << 63;

const PAGE_4K: u64 = 4096;
const PAGE_2M: u64 = 2 * 1024 * 1024;
const PAGE_1G: u64 = 1024 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct X86TlbEntry {
    va_base: u64,
    pa_base: u64,
    page_size: u64,
    writable: bool,
    user: bool,
    nx: bool,
    global: bool,
    dirty: bool,
    pcid: u16,
}

/// 4-level / 5-level `x86_64` paging unit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86Paging {
    /// `CR0` control register.
    pub cr0: u64,
    /// `CR3` page-directory-pointer base (and `PCID` in low 12 bits when `CR4.PCIDE=1`).
    pub cr3: u64,
    /// `CR4` control register.
    pub cr4: u64,
    /// `IA32_EFER` MSR.
    pub efer: u64,
    /// `RFLAGS.AC` alignment-check flag (exempts supervisor reads/writes from `SMAP` when `true`).
    pub rflags_ac: bool,
    /// Implemented physical address width `MAXPHYADDR` (clamped to `36..=52`, default `48`).
    pub max_phys_bits: u8,
    /// Update `A` and `D` bits in backing physical memory on translation.
    pub update_ad_bits: bool,
    /// Deterministic TLB cache keyed by `(pcid_or_global, vpn_4k)`.
    tlb: BTreeMap<(u16, u64), X86TlbEntry>,
    #[serde(skip)]
    fast_tlb: FastTlbCache<X86TlbEntry>,
}

impl Default for X86Paging {
    fn default() -> Self {
        Self::new(0)
    }
}

impl X86Paging {
    /// Construct a new 4-level `x86_64` paging unit with paging, PAE, LME, and NXE enabled.
    #[must_use]
    pub fn new(cr3: u64) -> Self {
        Self {
            cr0: CR0_PG | CR0_WP,
            cr3,
            cr4: CR4_PAE | CR4_PGE,
            efer: EFER_LME | EFER_NXE,
            rflags_ac: false,
            max_phys_bits: 48,
            update_ad_bits: true,
            tlb: BTreeMap::new(),
            fast_tlb: FastTlbCache::new(),
        }
    }

    /// Return `true` when 5-level paging (`CR4.LA57`) is enabled.
    #[must_use]
    pub const fn is_la57(&self) -> bool {
        (self.cr4 & CR4_LA57) != 0
    }

    /// Return `true` if `va` is canonical for the active 4-level or 5-level mode.
    #[must_use]
    pub const fn is_canonical(&self, va: u64) -> bool {
        let sign_bit = if self.is_la57() { 56 } else { 47 };
        let shifted = (va as i64) >> sign_bit;
        shifted == 0 || shifted == -1
    }

    /// Return the active 12-bit PCID (`0` when `CR4.PCIDE` is clear).
    #[must_use]
    pub const fn active_pcid(&self) -> u16 {
        if (self.cr4 & CR4_PCIDE) != 0 {
            (self.cr3 & 0xfff) as u16
        } else {
            0
        }
    }

    /// Reload `CR3`, invalidating non-global TLB entries for the active PCID (or all entries
    /// if `flush_global` is `true` or `CR4.PGE` is clear).
    ///
    /// When `CR4.PCIDE=1` and bit 63 (`no-flush`) is set in `new_cr3`, existing non-global
    /// entries are retained.
    pub fn reload_cr3(&mut self, new_cr3: u64, flush_global: bool) {
        let pcide = (self.cr4 & CR4_PCIDE) != 0;
        let no_flush = pcide && (new_cr3 & (1 << 63)) != 0 && !flush_global;
        self.cr3 = new_cr3 & !(1 << 63);
        if no_flush {
            return;
        }
        let pge = (self.cr4 & CR4_PGE) != 0;
        let new_pcid = self.active_pcid();
        if flush_global || !pge {
            self.tlb.clear();
            self.fast_tlb.clear_all();
        } else {
            self.tlb
                .retain(|_, entry| entry.global || (pcide && entry.pcid != new_pcid));
            self.fast_tlb
                .retain(|entry| entry.global || (pcide && entry.pcid != new_pcid));
        }
    }

    /// Execute `INVLPG va`, invalidating all matching TLB entries (including global entries).
    ///
    /// Per the Intel SDM, `INVLPG` on a non-canonical address is a no-op.
    pub fn invlpg(&mut self, va: u64) {
        let _span = self.invlpg_span(va);
    }

    /// Execute `INVLPG va` and return the largest evicted `(va_base, page_size)` span so callers
    /// can flush all sibling 4 KiB sub-pages of an evicted `2 MiB` or `1 GiB` large page.
    pub fn invlpg_span(&mut self, va: u64) -> Option<(u64, u64)> {
        if !self.is_canonical(va) {
            return None;
        }
        let mut evicted: Option<(u64, u64)> = None;
        self.tlb.retain(|_, e| {
            if va >= e.va_base && va - e.va_base < e.page_size {
                if evicted.is_none_or(|(_, sz)| e.page_size > sz) {
                    evicted = Some((e.va_base, e.page_size));
                }
                false
            } else {
                true
            }
        });
        self.fast_tlb.invalidate_va(va);
        evicted
    }

    /// Return the current number of cached TLB entries.
    #[must_use]
    pub fn tlb_len(&self) -> usize {
        self.tlb.len()
    }

    fn phys_mask(&self) -> u64 {
        let bits = self.max_phys_bits.clamp(36, 52);
        ((1u64 << bits) - 1) & !0xfff
    }

    fn reserved_phys_mask(&self) -> u64 {
        let bits = self.max_phys_bits.clamp(36, 52);
        if bits >= 52 {
            0
        } else {
            ((1u64 << 52) - 1) ^ ((1u64 << bits) - 1)
        }
    }

    fn check_reserved(
        &self,
        vaddr: u64,
        entry: u64,
        level: u8,
        is_leaf: bool,
        page_size: u64,
    ) -> Result<(), TranslationFault> {
        let nxe = (self.efer & EFER_NXE) != 0;
        if !nxe && (entry & PTE_NX) != 0 {
            return Err(TranslationFault::s1(
                vaddr,
                TranslationFaultKind::ReservedBit,
                level,
                "NX bit set while EFER.NXE=0",
            ));
        }
        if (entry & self.reserved_phys_mask()) != 0 {
            return Err(TranslationFault::s1(
                vaddr,
                TranslationFaultKind::ReservedBit,
                level,
                format!(
                    "reserved physical address bit set above MAXPHYADDR={}",
                    self.max_phys_bits
                ),
            ));
        }
        if (level == 5 || level == 4) && (entry & PTE_PS) != 0 {
            return Err(TranslationFault::s1(
                vaddr,
                TranslationFaultKind::ReservedBit,
                level,
                format!("PS bit reserved in PML{level}E"),
            ));
        }
        if is_leaf && page_size > PAGE_4K {
            // Bits 13..log2(page_size) must be zero (bit 12 is PAT for large pages).
            let low_mask = (page_size - 1) & !0x1fff;
            if (entry & low_mask) != 0 {
                return Err(TranslationFault::s1(
                    vaddr,
                    TranslationFaultKind::MisalignedSuperpage,
                    level,
                    format!("misaligned/reserved bits in {page_size}-byte page descriptor"),
                ));
            }
        }
        Ok(())
    }

    fn check_perms(
        &self,
        req: TranslateRequest,
        entry: &X86TlbEntry,
    ) -> Result<(), TranslationFault> {
        let is_user = req.priv_level == 0;
        let is_write = req.kind.is_write();
        let is_exec = req.kind == AccessKind::Exec;
        let wp = (self.cr0 & CR0_WP) != 0;
        let smep = (self.cr4 & CR4_SMEP) != 0;
        let smap = (self.cr4 & CR4_SMAP) != 0;

        if is_user {
            if !entry.user {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "user access to supervisor page",
                ));
            }
            if is_write && !entry.writable {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "user write to read-only page",
                ));
            }
            if is_exec && entry.nx {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "user execute on NX page",
                ));
            }
        } else {
            if is_write && wp && !entry.writable {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "supervisor write to read-only page with CR0.WP=1",
                ));
            }
            if is_exec && entry.nx {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "supervisor execute on NX page",
                ));
            }
            if is_exec && smep && entry.user {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "SMEP blocked supervisor execute of user page",
                ));
            }
            if !is_exec && smap && entry.user && !self.rflags_ac {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PermissionDenied,
                    1,
                    "SMAP blocked supervisor data access to user page (AC=0)",
                ));
            }
        }
        Ok(())
    }

    fn lookup_tlb(&mut self, va: u64) -> Option<X86TlbEntry> {
        let pcid = self.active_pcid();
        let cur_ctx = u64::from(pcid);
        let glob_ctx = u64::MAX;
        if let Some(hit) = self.fast_tlb.lookup(va, cur_ctx, glob_ctx) {
            return Some(hit);
        }
        if self.fast_tlb.is_complete() || self.tlb.is_empty() {
            return None;
        }
        let vpn = va >> 12;
        if let Some(&e) = self.tlb.get(&(pcid, vpn)) {
            let ctx = if e.global {
                glob_ctx
            } else {
                u64::from(e.pcid)
            };
            self.fast_tlb.insert(e.va_base, e.page_size, ctx, e);
            return Some(e);
        }
        if pcid != 0
            && let Some(&e) = self.tlb.get(&(0, vpn))
            && e.global
        {
            self.fast_tlb.insert(e.va_base, e.page_size, glob_ctx, e);
            return Some(e);
        }
        // Check 2M and 1G superpage base VPNs.
        for shift in [21u32, 30u32] {
            let base_vpn = (va & !((1u64 << shift) - 1)) >> 12;
            if let Some(&e) = self.tlb.get(&(pcid, base_vpn))
                && e.page_size == (1u64 << shift)
            {
                let ctx = if e.global {
                    glob_ctx
                } else {
                    u64::from(e.pcid)
                };
                self.fast_tlb.insert(e.va_base, e.page_size, ctx, e);
                return Some(e);
            }
            if pcid != 0
                && let Some(&e) = self.tlb.get(&(0, base_vpn))
                && e.global
                && e.page_size == (1u64 << shift)
            {
                self.fast_tlb.insert(e.va_base, e.page_size, glob_ctx, e);
                return Some(e);
            }
        }
        None
    }

    fn finish_result(req: TranslateRequest, entry: &X86TlbEntry) -> TranslationResult {
        let mut perms = TranslationPerms::READ;
        if entry.writable {
            perms |= TranslationPerms::WRITE;
        }
        if !entry.nx {
            perms |= TranslationPerms::EXEC;
        }
        if entry.user {
            perms |= TranslationPerms::USER;
        }
        if entry.global {
            perms |= TranslationPerms::GLOBAL;
        }
        let off = req.vaddr & (entry.page_size - 1);
        TranslationResult {
            paddr: entry.pa_base | off,
            perms,
            security: req.security,
            page_size: entry.page_size,
            global: entry.global,
        }
    }
}

impl AddressTranslator for X86Paging {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        if (self.cr0 & CR0_PG) == 0 {
            return Ok(TranslationResult {
                paddr: req.vaddr,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: PAGE_4K,
                global: false,
            });
        }
        if (self.cr4 & CR4_PAE) == 0 || (self.efer & EFER_LME) == 0 {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::Disabled,
                0,
                "IA-32e paging requires CR4.PAE=1 and EFER.LME=1",
            ));
        }
        if !self.is_canonical(req.vaddr) {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::NonCanonical,
                0,
                "non-canonical linear address",
            ));
        }

        if let Some(cached) = self.lookup_tlb(req.vaddr)
            && (!req.kind.is_write() || cached.dirty || !self.update_ad_bits)
        {
            self.check_perms(req, &cached)?;
            return Ok(Self::finish_result(req, &cached));
        }

        let start_level: u8 = if self.is_la57() { 5 } else { 4 };
        let phys_mask = self.phys_mask();
        let cr3_res_mask = if (self.cr4 & CR4_PCIDE) != 0 {
            self.reserved_phys_mask() | 0x7ff0_0000_0000_0000
        } else {
            self.reserved_phys_mask() | 0xfff0_0000_0000_0000
        };
        if (self.cr3 & cr3_res_mask) != 0 {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::ReservedBit,
                start_level,
                format!("reserved bit set in CR3={:#x}", self.cr3),
            ));
        }
        let nxe = (self.efer & EFER_NXE) != 0;
        let pge = (self.cr4 & CR4_PGE) != 0;
        let mut table_pa = self.cr3 & phys_mask;
        let mut writable = true;
        let mut user = true;
        let mut nx = false;

        let mut level = start_level;
        loop {
            let shift = 12 + 9 * u32::from(level - 1);
            let idx = (req.vaddr >> shift) & 0x1ff;
            let pte_pa = table_pa + idx * 8;
            let pte = mem.read_u64_le(pte_pa).map_err(|e| {
                TranslationFault::s1(req.vaddr, TranslationFaultKind::ExternalAbort, level, e)
            })?;
            if (pte & PTE_P) == 0 {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::TranslationLevel(level),
                    level,
                    format!("page-table entry not present at level {level}"),
                ));
            }

            let is_leaf = level == 1 || ((level == 2 || level == 3) && (pte & PTE_PS) != 0);
            let page_size = match (level, is_leaf) {
                (3, true) => PAGE_1G,
                (2, true) => PAGE_2M,
                _ => PAGE_4K,
            };
            self.check_reserved(req.vaddr, pte, level, is_leaf, page_size)?;

            writable &= (pte & PTE_W) != 0;
            user &= (pte & PTE_U) != 0;
            if nxe {
                nx |= (pte & PTE_NX) != 0;
            }

            if !is_leaf {
                if self.update_ad_bits && (pte & PTE_A) == 0 {
                    mem.write_u64_le(pte_pa, pte | PTE_A).map_err(|e| {
                        TranslationFault::s1(
                            req.vaddr,
                            TranslationFaultKind::ExternalAbort,
                            level,
                            e,
                        )
                    })?;
                }
                table_pa = pte & phys_mask;
                level -= 1;
                continue;
            }

            let global = pge && (pte & PTE_G) != 0;
            let pa_base = (pte & phys_mask) & !(page_size - 1);
            let va_base = req.vaddr & !(page_size - 1);
            let dirty = (pte & PTE_D) != 0;
            let mut tlb_entry = X86TlbEntry {
                va_base,
                pa_base,
                page_size,
                writable,
                user,
                nx,
                global,
                dirty,
                pcid: if global { 0 } else { self.active_pcid() },
            };
            self.check_perms(req, &tlb_entry)?;

            if self.update_ad_bits {
                let mut new_pte = pte | PTE_A;
                if req.kind.is_write() && !dirty {
                    new_pte |= PTE_D;
                    tlb_entry.dirty = true;
                }
                if new_pte != pte {
                    mem.write_u64_le(pte_pa, new_pte).map_err(|e| {
                        TranslationFault::s1(
                            req.vaddr,
                            TranslationFaultKind::ExternalAbort,
                            level,
                            e,
                        )
                    })?;
                }
            }
            let key = (tlb_entry.pcid, va_base >> 12);
            let _prev = self.tlb.insert(key, tlb_entry);
            let ctx = if tlb_entry.global {
                u64::MAX
            } else {
                u64::from(tlb_entry.pcid)
            };
            self.fast_tlb
                .insert(tlb_entry.va_base, tlb_entry.page_size, ctx, tlb_entry);
            return Ok(Self::finish_result(req, &tlb_entry));
        }
    }

    fn invalidate_va(&mut self, vpn: gndli_core::AlignedVpn) {
        self.invlpg(vpn.as_va());
    }

    fn invalidate_all(&mut self) {
        self.tlb.clear();
        self.fast_tlb.clear_all();
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}
