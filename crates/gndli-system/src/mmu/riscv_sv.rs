//! Clean-room RISC-V `Sv39`/`Sv48`/`Sv57` MMU and 64-entry Physical Memory Protection (PMP).
//!
//! Enforces canonical sign-extension, reserved PTE bits (`63..54`, `R=0 W=1`, non-leaf `D/A/U`),
//! misaligned superpages, `U`/`SUM`/`MXR`, `A`/`D` flags, `SFENCE.VMA`, and sticky `PMP`
//! lock bit `L` (including blocking writes to `pmpaddr[i-1]` when entry `i` is locked `TOR`!).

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

/// Total number of architectural RV64 PMP entries (`pmpcfg0..15`, `pmpaddr0..63`).
pub const PMP_ENTRIES: usize = 64;

/// PMP configuration bit `R` (read).
pub const PMP_R: u8 = 1 << 0;
/// PMP configuration bit `W` (write).
pub const PMP_W: u8 = 1 << 1;
/// PMP configuration bit `X` (execute).
pub const PMP_X: u8 = 1 << 2;
/// PMP configuration bit `L` (lock until reset; also enforces permissions in M-mode).
pub const PMP_L: u8 = 1 << 7;

const PTE_V: u64 = 1 << 0;
const PTE_R: u64 = 1 << 1;
const PTE_W: u64 = 1 << 2;
const PTE_X: u64 = 1 << 3;
const PTE_U: u64 = 1 << 4;
const PTE_G: u64 = 1 << 5;
const PTE_A: u64 = 1 << 6;
const PTE_D: u64 = 1 << 7;
const PTE_RESERVED_HIGH: u64 = 0xffc0_0000_0000_0000; // bits 63..54

/// RISC-V privilege modes.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum RiscvPriv {
    /// User / Application mode (`U = 0`).
    #[default]
    User = 0,
    /// Supervisor mode (`S = 1`).
    Supervisor = 1,
    /// Machine mode (`M = 3`).
    Machine = 3,
}

impl RiscvPriv {
    /// Map a generic privilege level (`0=U, 1..=2=S, >=3=M`) to [`RiscvPriv`].
    #[must_use]
    pub const fn from_level(level: u8) -> Self {
        match level {
            0 => Self::User,
            1 | 2 => Self::Supervisor,
            _ => Self::Machine,
        }
    }
}

/// RISC-V `satp.MODE` virtual-addressing scheme.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SvMode {
    /// No translation or protection (`satp.MODE = 0`).
    #[default]
    Bare = 0,
    /// 3-level, 39-bit virtual addressing (`satp.MODE = 8`).
    Sv39 = 8,
    /// 4-level, 48-bit virtual addressing (`satp.MODE = 9`).
    Sv48 = 9,
    /// 5-level, 57-bit virtual addressing (`satp.MODE = 10`).
    Sv57 = 10,
}

impl SvMode {
    /// Decode `satp[63:60]`.
    #[must_use]
    pub const fn from_satp_mode(mode: u64) -> Option<Self> {
        match mode {
            0 => Some(Self::Bare),
            8 => Some(Self::Sv39),
            9 => Some(Self::Sv48),
            10 => Some(Self::Sv57),
            _ => None,
        }
    }

    const fn levels(self) -> usize {
        match self {
            Self::Bare => 0,
            Self::Sv39 => 3,
            Self::Sv48 => 4,
            Self::Sv57 => 5,
        }
    }

    const fn sign_bit(self) -> u32 {
        match self {
            Self::Bare => 63,
            Self::Sv39 => 38,
            Self::Sv48 => 47,
            Self::Sv57 => 56,
        }
    }
}

/// PMP address-matching mode encoded in `pmpcfg[i][4:3]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PmpMatch {
    /// Disabled entry (`A = 0`).
    #[default]
    Off = 0,
    /// Top-of-range (`A = 1`): `[pmpaddr[i-1] << 2, pmpaddr[i] << 2)`.
    Tor = 1,
    /// Naturally aligned 4-byte region (`A = 2`).
    Na4 = 2,
    /// Naturally aligned power-of-two region `>= 8` bytes (`A = 3`).
    Napot = 3,
}

impl PmpMatch {
    /// Extract address-matching mode from a `pmpcfg` byte.
    #[must_use]
    pub const fn from_cfg(cfg: u8) -> Self {
        match (cfg >> 3) & 0b11 {
            0 => Self::Off,
            1 => Self::Tor,
            2 => Self::Na4,
            _ => Self::Napot,
        }
    }

    /// Encode this mode into bits `[4:3]` of a `pmpcfg` byte.
    #[must_use]
    pub const fn to_cfg_bits(self) -> u8 {
        (self as u8) << 3
    }
}

/// 64-entry RISC-V Physical Memory Protection (PMP) unit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pmp {
    cfg: Vec<u8>,
    addr: Vec<u64>,
}

impl Default for Pmp {
    fn default() -> Self {
        Self::new()
    }
}

impl Pmp {
    /// Create a reset (all-`OFF`, unlocked) 64-entry PMP unit.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cfg: vec![0u8; PMP_ENTRIES],
            addr: vec![0u64; PMP_ENTRIES],
        }
    }

    /// Reset all PMP entries (the only way to clear `L`-locked entries).
    pub fn reset(&mut self) {
        self.cfg.fill(0);
        self.addr.fill(0);
    }

    /// Read `pmpcfg[idx]` (`0` if out of range).
    #[must_use]
    pub fn read_cfg(&self, idx: usize) -> u8 {
        self.cfg.get(idx).copied().unwrap_or(0)
    }

    /// Read `pmpaddr[idx]` (`0` if out of range).
    #[must_use]
    pub fn read_addr(&self, idx: usize) -> u64 {
        self.addr.get(idx).copied().unwrap_or(0)
    }

    /// Write `pmpcfg[idx]`. Ignored if out of range or `L=1` (sticky lock).
    ///
    /// Returns `true` if the write took effect.
    pub fn write_cfg(&mut self, idx: usize, val: u8) -> bool {
        let Some(slot) = self.cfg.get_mut(idx) else {
            return false;
        };
        if (*slot & PMP_L) != 0 {
            return false;
        }
        // Reserved W=1, R=0 combination is cleared per WARL rule (bits 1..0 -> 00).
        let mut sanitized = val & (PMP_R | PMP_W | PMP_X | 0x18 | PMP_L);
        if (sanitized & PMP_R) == 0 && (sanitized & PMP_W) != 0 {
            sanitized &= !PMP_W;
        }
        *slot = sanitized;
        true
    }

    /// Write `pmpaddr[idx]`. Ignored if out of range, entry `idx` is locked (`L=1`), **or**
    /// entry `idx + 1` is locked with `A == TOR` (predecessor lock rule).
    ///
    /// Returns `true` if the write took effect.
    pub fn write_addr(&mut self, idx: usize, val: u64) -> bool {
        if idx >= PMP_ENTRIES {
            return false;
        }
        if (self.cfg[idx] & PMP_L) != 0 {
            return false;
        }
        if idx + 1 < PMP_ENTRIES {
            let next_cfg = self.cfg[idx + 1];
            if (next_cfg & PMP_L) != 0 && PmpMatch::from_cfg(next_cfg) == PmpMatch::Tor {
                return false;
            }
        }
        self.addr[idx] = val & ((1u64 << 54) - 1);
        true
    }

    /// Return the half-open `[start, end)` byte range (in `u128` to represent `2^64`) of entry `idx`.
    #[must_use]
    pub fn entry_range(&self, idx: usize) -> Option<(u128, u128)> {
        let cfg = *self.cfg.get(idx)?;
        match PmpMatch::from_cfg(cfg) {
            PmpMatch::Off => None,
            PmpMatch::Tor => {
                let lo = if idx == 0 {
                    0u128
                } else {
                    u128::from(self.addr[idx - 1]) << 2
                };
                let hi = u128::from(self.addr[idx]) << 2;
                if lo < hi { Some((lo, hi)) } else { None }
            }
            PmpMatch::Na4 => {
                let base = u128::from(self.addr[idx]) << 2;
                Some((base, base + 4))
            }
            PmpMatch::Napot => {
                let a = self.addr[idx];
                let trailing_ones = a.trailing_ones();
                if trailing_ones >= 61 {
                    Some((0, 1u128 << 64))
                } else {
                    let size = 1u128 << (trailing_ones + 3);
                    let mask = !((1u64 << trailing_ones) - 1);
                    let base = u128::from(a & mask) << 2;
                    Some((base, base + size))
                }
            }
        }
    }

    /// Check whether `priv_mode` may perform `kind` on `[paddr, paddr + size)`.
    pub fn check(&self, paddr: u64, size: u64, priv_mode: RiscvPriv, kind: AccessKind) -> bool {
        if size == 0 {
            return true;
        }
        let start = u128::from(paddr);
        let end = start + u128::from(size);
        for i in 0..PMP_ENTRIES {
            let Some((lo, hi)) = self.entry_range(i) else {
                continue;
            };
            if end <= lo || start >= hi {
                continue;
            }
            // Partial overlap with a matching PMP entry is denied per spec.
            if start < lo || end > hi {
                return false;
            }
            let cfg = self.cfg[i];
            let locked = (cfg & PMP_L) != 0;
            if priv_mode == RiscvPriv::Machine && !locked {
                return true;
            }
            return match kind {
                AccessKind::Read | AccessKind::DmaRead => (cfg & PMP_R) != 0,
                AccessKind::Write | AccessKind::DmaWrite => (cfg & PMP_W) != 0,
                AccessKind::Exec => (cfg & PMP_X) != 0,
            };
        }
        // No matching entry: M-mode allowed by default, S/U-mode denied by default.
        priv_mode == RiscvPriv::Machine
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SvTlbEntry {
    va_base: u64,
    pa_base: u64,
    page_size: u64,
    read: bool,
    write: bool,
    exec: bool,
    user: bool,
    global: bool,
    dirty: bool,
    asid: u16,
}

/// RISC-V `Sv39`/`Sv48`/`Sv57` virtual-memory unit paired with [`Pmp`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiscvSv {
    /// `satp` CSR (`MODE[63:60] | ASID[59:44] | PPN[43:0]`).
    pub satp: u64,
    /// `mstatus.SUM` (permit supervisor data R/W to `U=1` pages; never exec).
    pub sum: bool,
    /// `mstatus.MXR` (make `X=1` pages readable).
    pub mxr: bool,
    /// When `true`, enforce `self.pmp` on every translated access and page-table walk.
    pub enforce_pmp: bool,
    /// When `true`, update `A`/`D` bits automatically (`Svadu`) instead of faulting.
    pub svadu: bool,
    /// Integrated 64-entry PMP unit.
    pub pmp: Pmp,
    tlb: BTreeMap<(u16, u64), SvTlbEntry>,
    #[serde(skip)]
    fast_tlb: FastTlbCache<SvTlbEntry>,
}

impl Default for RiscvSv {
    fn default() -> Self {
        Self::new(0)
    }
}

impl RiscvSv {
    /// Construct a new RISC-V MMU with `satp` and PMP enforcement disabled by default.
    #[must_use]
    pub fn new(satp: u64) -> Self {
        Self {
            satp,
            sum: false,
            mxr: false,
            enforce_pmp: false,
            svadu: false,
            pmp: Pmp::new(),
            tlb: BTreeMap::new(),
            fast_tlb: FastTlbCache::new(),
        }
    }

    /// Encode a `satp` CSR value.
    #[must_use]
    pub const fn encode_satp(mode: SvMode, asid: u16, root_ppn: u64) -> u64 {
        ((mode as u64) << 60) | ((asid as u64) << 44) | (root_ppn & ((1u64 << 44) - 1))
    }

    /// Decode `satp.MODE`.
    #[must_use]
    pub const fn mode(&self) -> Option<SvMode> {
        SvMode::from_satp_mode(self.satp >> 60)
    }

    /// Extract `satp.ASID`.
    #[must_use]
    pub const fn asid(&self) -> u16 {
        ((self.satp >> 44) & 0xffff) as u16
    }

    /// Extract `satp.PPN << 12`.
    #[must_use]
    pub const fn root_table_pa(&self) -> u64 {
        (self.satp & ((1u64 << 44) - 1)) << 12
    }

    /// Return `true` if `va` is canonically sign-extended for `mode`.
    #[must_use]
    pub const fn is_canonical(mode: SvMode, va: u64) -> bool {
        if matches!(mode, SvMode::Bare) {
            return true;
        }
        let shifted = (va as i64) >> mode.sign_bit();
        shifted == 0 || shifted == -1
    }

    /// Execute `SFENCE.VMA` with optional `va` and `asid` filters (`None` = wildcard).
    pub fn sfence_vma(&mut self, va: Option<u64>, asid: Option<u16>) {
        let _span = self.sfence_vma_span(va, asid);
    }

    /// Execute `SFENCE.VMA` and, when `va` is `Some`, return the largest evicted `(va_base, page_size)`
    /// span so callers can invalidate all sibling 4 KiB sub-pages of an evicted superpage.
    pub fn sfence_vma_span(&mut self, va: Option<u64>, asid: Option<u16>) -> Option<(u64, u64)> {
        let mut evicted: Option<(u64, u64)> = None;
        let mut record = |e: &SvTlbEntry| {
            if evicted.is_none_or(|(_, sz)| e.page_size > sz) {
                evicted = Some((e.va_base, e.page_size));
            }
        };
        match (va, asid) {
            (None, None) => {
                self.tlb.clear();
                self.fast_tlb.clear_all();
            }
            (Some(v), None) => {
                self.tlb.retain(|_, e| {
                    if v >= e.va_base && v - e.va_base < e.page_size {
                        record(e);
                        false
                    } else {
                        true
                    }
                });
                self.fast_tlb.invalidate_va(v);
            }
            (None, Some(a)) => {
                self.tlb.retain(|_, e| e.global || e.asid != a);
                self.fast_tlb.retain(|e| e.global || e.asid != a);
            }
            (Some(v), Some(a)) => {
                self.tlb.retain(|_, e| {
                    if !e.global && e.asid == a && v >= e.va_base && v - e.va_base < e.page_size {
                        record(e);
                        false
                    } else {
                        true
                    }
                });
                self.fast_tlb.retain(|e| {
                    e.global || e.asid != a || !(v >= e.va_base && v - e.va_base < e.page_size)
                });
            }
        }
        evicted
    }

    /// Return the current TLB entry count.
    #[must_use]
    pub fn tlb_len(&self) -> usize {
        self.tlb.len()
    }

    fn check_perms(
        &self,
        req: TranslateRequest,
        priv_mode: RiscvPriv,
        e: &SvTlbEntry,
    ) -> Result<TranslationResult, TranslationFault> {
        match priv_mode {
            RiscvPriv::User => {
                if !e.user {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::PermissionDenied,
                        0,
                        "U-mode access to supervisor page",
                    ));
                }
            }
            RiscvPriv::Supervisor => {
                if e.user && (req.kind == AccessKind::Exec || !self.sum) {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::PermissionDenied,
                        0,
                        "S-mode access to U=1 page denied",
                    ));
                }
            }
            RiscvPriv::Machine => {}
        }
        let allowed = match req.kind {
            AccessKind::Read | AccessKind::DmaRead => e.read || (self.mxr && e.exec),
            AccessKind::Write | AccessKind::DmaWrite => e.write,
            AccessKind::Exec => e.exec,
        };
        if !allowed {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::PermissionDenied,
                0,
                format!("Sv permission denied for {:?}", req.kind),
            ));
        }
        let paddr = e.pa_base | (req.vaddr & (e.page_size - 1));
        if self.enforce_pmp && !self.pmp.check(paddr, 1, priv_mode, req.kind) {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::PmpFault,
                0,
                format!("PMP denied {:?} at PA {paddr:#x}", req.kind),
            ));
        }
        let mut perms = TranslationPerms::empty();
        if e.read {
            perms |= TranslationPerms::READ;
        }
        if e.write {
            perms |= TranslationPerms::WRITE;
        }
        if e.exec {
            perms |= TranslationPerms::EXEC;
        }
        if e.user {
            perms |= TranslationPerms::USER;
        }
        if e.global {
            perms |= TranslationPerms::GLOBAL;
        }
        Ok(TranslationResult {
            paddr,
            perms,
            security: req.security,
            // PMP checks are evaluated at the requested PA, so never advertise a superpage span
            // larger than 4 KiB while `enforce_pmp` is active (sibling pages may have distinct PMP).
            page_size: if self.enforce_pmp { 4096 } else { e.page_size },
            global: e.global,
        })
    }

    fn lookup_tlb(&mut self, va: u64) -> Option<SvTlbEntry> {
        let asid = self.asid();
        let cur_ctx = u64::from(asid);
        let glob_ctx = u64::MAX;
        if let Some(hit) = self.fast_tlb.lookup(va, cur_ctx, glob_ctx) {
            return Some(hit);
        }
        if self.fast_tlb.is_complete() || self.tlb.is_empty() {
            return None;
        }
        let shifts = [12u32, 21, 30, 39, 48];
        for key_asid in [asid, 0] {
            for shift in shifts {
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
}

impl AddressTranslator for RiscvSv {
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        let priv_mode = RiscvPriv::from_level(req.priv_level);
        let mode = self.mode().ok_or_else(|| {
            TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::Disabled,
                0,
                "unsupported satp.MODE",
            )
        })?;
        if priv_mode == RiscvPriv::Machine || mode == SvMode::Bare {
            if self.enforce_pmp && !self.pmp.check(req.vaddr, 1, priv_mode, req.kind) {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PmpFault,
                    0,
                    format!("PMP denied {:?} at PA {:#x}", req.kind, req.vaddr),
                ));
            }
            return Ok(TranslationResult {
                paddr: req.vaddr,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: 4096,
                global: true,
            });
        }
        if !Self::is_canonical(mode, req.vaddr) {
            return Err(TranslationFault::s1(
                req.vaddr,
                TranslationFaultKind::NonCanonical,
                0,
                format!("non-canonical virtual address for {mode:?}"),
            ));
        }

        if let Some(cached) = self.lookup_tlb(req.vaddr)
            && (!req.kind.is_write() || cached.dirty)
        {
            return self.check_perms(req, priv_mode, &cached);
        }

        let mut table_pa = self.root_table_pa();
        let mut level = mode.levels() - 1;
        loop {
            let shift = 12 + 9 * level;
            let vpn_i = (req.vaddr >> shift) & 0x1ff;
            let pte_pa = table_pa + vpn_i * 8;
            if self.enforce_pmp
                && !self
                    .pmp
                    .check(pte_pa, 8, RiscvPriv::Supervisor, AccessKind::Read)
            {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::PmpFault,
                    level as u8,
                    format!("PMP denied PTE read at {pte_pa:#x}"),
                ));
            }
            let pte = mem.read_u64_le(pte_pa).map_err(|e| {
                TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::ExternalAbort,
                    level as u8,
                    e,
                )
            })?;
            if (pte & PTE_V) == 0 {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::TranslationLevel(level as u8),
                    level as u8,
                    "PTE V bit clear",
                ));
            }
            let r = (pte & PTE_R) != 0;
            let w = (pte & PTE_W) != 0;
            let x = (pte & PTE_X) != 0;
            if (!r && w) || (pte & PTE_RESERVED_HIGH) != 0 {
                return Err(TranslationFault::s1(
                    req.vaddr,
                    TranslationFaultKind::ReservedBit,
                    level as u8,
                    "reserved PTE encoding (R=0,W=1 or high reserved bits)",
                ));
            }
            let ppn = (pte >> 10) & ((1u64 << 44) - 1);
            if !r && !x {
                // Non-leaf pointer.
                if (pte & (PTE_D | PTE_A | PTE_U)) != 0 {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::ReservedBit,
                        level as u8,
                        "non-leaf PTE has D/A/U bit set",
                    ));
                }
                if level == 0 {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::TranslationLevel(0),
                        0,
                        "non-leaf PTE at level 0",
                    ));
                }
                table_pa = ppn << 12;
                level -= 1;
                continue;
            }

            // Leaf PTE: verify superpage alignment (`ppn[level-1..0] == 0`).
            if level > 0 {
                let low_ppn_mask = (1u64 << (9 * level)) - 1;
                if (ppn & low_ppn_mask) != 0 {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::MisalignedSuperpage,
                        level as u8,
                        format!("misaligned superpage at level {level}"),
                    ));
                }
            }

            let mut a = (pte & PTE_A) != 0;
            let mut d = (pte & PTE_D) != 0;
            let page_size = 1u64 << (12 + 9 * level);
            let va_base = req.vaddr & !(page_size - 1);
            let pa_base = ppn << 12;
            let global = (pte & PTE_G) != 0;
            let mut entry = SvTlbEntry {
                va_base,
                pa_base,
                page_size,
                read: r,
                write: w,
                exec: x,
                user: (pte & PTE_U) != 0,
                global,
                dirty: d,
                asid: if global { 0 } else { self.asid() },
            };
            let result = self.check_perms(req, priv_mode, &entry)?;

            if !a || (req.kind.is_write() && !d) {
                if !self.svadu {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::AccessFlag,
                        level as u8,
                        "PTE A or D bit clear",
                    ));
                }
                let mut new_pte = pte | PTE_A;
                a = true;
                if req.kind.is_write() {
                    new_pte |= PTE_D;
                    d = true;
                }
                if self.enforce_pmp
                    && !self
                        .pmp
                        .check(pte_pa, 8, RiscvPriv::Supervisor, AccessKind::Write)
                {
                    return Err(TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::PmpFault,
                        level as u8,
                        format!("PMP denied Svadu PTE A/D write at {pte_pa:#x}"),
                    ));
                }
                mem.write_u64_le(pte_pa, new_pte).map_err(|e| {
                    TranslationFault::s1(
                        req.vaddr,
                        TranslationFaultKind::ExternalAbort,
                        level as u8,
                        e,
                    )
                })?;
                entry.dirty = d;
                let _ack = a;
            }
            let _prev = self.tlb.insert((entry.asid, va_base >> 12), entry);
            let ctx = if entry.global {
                u64::MAX
            } else {
                u64::from(entry.asid)
            };
            self.fast_tlb
                .insert(entry.va_base, entry.page_size, ctx, entry);
            return Ok(result);
        }
    }

    fn invalidate_va(&mut self, vpn: gndli_core::AlignedVpn) {
        self.sfence_vma(Some(vpn.as_va()), None);
    }

    fn invalidate_all(&mut self) {
        self.sfence_vma(None, None);
    }

    fn fidelity(&self) -> ExecutionFidelity {
        ExecutionFidelity::Architectural
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let decoded: Self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        if decoded.pmp.cfg.len() != PMP_ENTRIES || decoded.pmp.addr.len() != PMP_ENTRIES {
            return Err(format!(
                "corrupt RiscvSv snapshot: invalid PMP lengths ({}, {}), expected {PMP_ENTRIES}",
                decoded.pmp.cfg.len(),
                decoded.pmp.addr.len()
            ));
        }
        *self = decoded;
        Ok(())
    }
}
