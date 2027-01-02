// SPDX-License-Identifier: MIT OR Apache-2.0
//! Targeted per-VA, per-ASID, and hugepage-preserving TLB shootdown helpers split from
//! `chip_ops.rs` to keep every source module strictly under `1,200` LOC.
//!
//! Prevents per-VA `TLBI` / `TLBIMVA` on a `1 MiB` / `2 MiB` / `1 GiB` hugepage from wiping
//! unchanged compiled kernel code blocks (`smc=17,990` pKVM / `15,193` ARM regression), while
//! preserving 100% airtight data-TLB and code-cache coherence.

#![forbid(unsafe_code)]

use gndli_core::AlignedVpn;

use crate::chip::Chip;
use crate::error::SysError;

/// Granularity of an architectural guest TLB maintenance operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TlbFlushScope {
    /// Full TLB invalidation (`TLBI VMALLE1*`/`ALLE*`, `SFENCE.VMA x0, x0`, `TLBIALL`).
    All,
    /// Single virtual address across all ASIDs (`INVLPG`, `TLBI VAAE1*`/`VAE2*`, `TLBIMVAA`).
    Va(AlignedVpn),
    /// Non-global entries for a single ASID (`TLBI ASIDE1*`, `SFENCE.VMA x0, asid`, `TLBIASID`).
    Asid(u16),
    /// Single virtual address scoped to one ASID (`TLBI VAE1*`/`VALE1*`, `SFENCE.VMA va, asid`).
    VaAsid { vpn: AlignedVpn, asid: u16 },
}

/// Decode an AArch64 `TLBI_*` userop name and optional register operand into a [`TlbFlushScope`].
#[must_use]
pub(crate) fn decode_a64_tlbi_scope(name: &str, arg: Option<u64>) -> TlbFlushScope {
    let Some(raw) = arg else {
        return TlbFlushScope::All;
    };
    let decode_va = |v: u64| AlignedVpn::from_va((((v << 20) as i64) >> 8) as u64);
    let asid = (raw >> 48) as u16;
    match name {
        "coproc_moveto_Invalidate_unified_TLB_by_MVA"
        | "coproc_moveto_Invalidate_unified_TLB_by_MVA_all_ASID" => {
            TlbFlushScope::Va(AlignedVpn::from_va(raw & 0xffff_f000))
        }
        "coproc_moveto_Invalidate_unified_TLB_by_ASID"
        | "coproc_moveto_Invalidate_unified_TLB_by_ASID_match" => {
            TlbFlushScope::Asid((raw & 0xff) as u16)
        }
        "TLBI_ASIDE1" | "TLBI_ASIDE1IS" | "TLBI_ASIDE1OS" => TlbFlushScope::Asid(asid),
        "TLBI_VAE1" | "TLBI_VAE1IS" | "TLBI_VAE1OS" | "TLBI_VALE1" | "TLBI_VALE1IS"
        | "TLBI_VALE1OS" => TlbFlushScope::VaAsid {
            vpn: decode_va(raw),
            asid,
        },
        "TLBI_VAAE1" | "TLBI_VAAE1IS" | "TLBI_VAAE1OS" | "TLBI_VAALE1" | "TLBI_VAALE1IS"
        | "TLBI_VAALE1OS" | "TLBI_VAE2" | "TLBI_VAE2IS" | "TLBI_VAE2OS" | "TLBI_VALE2"
        | "TLBI_VALE2IS" | "TLBI_VALE2OS" => TlbFlushScope::Va(decode_va(raw)),
        _ => TlbFlushScope::All,
    }
}

/// Decode a RISC-V `sfence.vma` operand pair `(rs1_va, rs2_asid)` into a [`TlbFlushScope`].
#[must_use]
pub(crate) fn decode_riscv_sfence_scope(
    va_arg: Option<u64>,
    asid_arg: Option<u64>,
) -> TlbFlushScope {
    let vpn = va_arg.filter(|&v| v != 0).map(AlignedVpn::from_va);
    let asid = asid_arg.filter(|&a| a != 0).map(|a| (a & 0xffff) as u16);
    match (vpn, asid) {
        (None, None) => TlbFlushScope::All,
        (Some(v), None) => TlbFlushScope::Va(v),
        (None, Some(a)) => TlbFlushScope::Asid(a),
        (Some(v), Some(a)) => TlbFlushScope::VaAsid { vpn: v, asid: a },
    }
}

const SMALL_SPAN_THRESHOLD: u64 = 64 * 1024;

impl Chip {
    /// Execute a targeted guest TLB invalidation with hugepage-safe selective code revalidation.
    pub(crate) fn apply_flush_tlb(&mut self, scope: TlbFlushScope) -> Result<(), SysError> {
        match scope {
            TlbFlushScope::All => self.flush_all_tlbs(),
            TlbFlushScope::Asid(asid) => {
                if let Some(ref tr) = self.translator {
                    tr.invalidate_asid(asid);
                }
                self.emu.mmu_mut().flush_all_tlbs();
                if let Some(jit) = self.jit.as_mut() {
                    let _flushed = jit.flush_data_tlbs(&self.emu)?;
                }
                Ok(())
            }
            TlbFlushScope::Va(aligned) => self.flush_tlb_va_targeted(aligned, None),
            TlbFlushScope::VaAsid { vpn, asid } => self.flush_tlb_va_targeted(vpn, Some(asid)),
        }
    }

    fn flush_tlb_va_targeted(
        &mut self,
        aligned: AlignedVpn,
        asid: Option<u16>,
    ) -> Result<(), SysError> {
        const PAGE: u64 = AlignedVpn::PAGE_SIZE;
        if self.translator.is_none() {
            return self.flush_tlb_vpn(aligned);
        }
        let evicted = self.translator.as_ref().and_then(|tr| match asid {
            Some(a) => tr.invalidate_va_asid_span(aligned, a),
            None => tr.invalidate_va_span(aligned),
        });
        let mmu = self.emu.mmu_mut();
        let span = match evicted {
            Some((va_base, size)) => {
                let span_len = size.max(PAGE);
                if span_len > SMALL_SPAN_THRESHOLD {
                    mmu.flush_all_tlbs();
                } else {
                    let mut off = 0u64;
                    while off < span_len {
                        mmu.invalidate_vpn(AlignedVpn::from_va(va_base.wrapping_add(off)));
                        off += PAGE;
                    }
                }
                Some((va_base, span_len))
            }
            None => {
                mmu.invalidate_vpn(aligned);
                None
            }
        };
        if let Some(jit) = self.jit.as_mut() {
            match span {
                // Only evict a narrow 4 KiB..=64 KiB VA span directly from the code cache.
                // When a hugepage (`1 MiB` / `2 MiB` / `1 GiB`) is evicted, flush data TLBs and
                // selectively revalidate compiled code pages so unchanged kernel `.text` blocks
                // stay hot instead of triggering tens of thousands of spurious recompiles.
                Some((va_base, span_len)) if span_len <= SMALL_SPAN_THRESHOLD => {
                    let _inv = jit.invalidate_range(va_base, span_len)?;
                }
                Some(_) | None => {
                    let _inv = jit.flush_data_tlbs(&self.emu)?;
                }
            }
        }
        Ok(())
    }
}
