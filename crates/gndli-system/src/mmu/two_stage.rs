// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generic two-stage (`GVA -> GPA -> HPA`) address translator and page-walk adapter.
//!
//! [`TwoStageTranslator`] composes any Stage-1 [`AddressTranslator`] with any Stage-2
//! [`AddressTranslator`]. Every Stage-1 descriptor fetch runs through [`Stage2WalkMem`],
//! which implements [`PageWalkMemory`] (and [`PhysMem`]) and translates descriptor GPAs
//! through Stage-2 with [`AccessKind::Read`] (and descriptor A/D writes with
//! [`AccessKind::Write`]). Stage-2 faults are normalized with `stage = 2` and the exact
//! faulting IPA, while distinguishing Stage-1 table-walk faults ([`Stage2FaultPhase::Stage1Walk`])
//! from final leaf IPA faults ([`Stage2FaultPhase::Leaf`]).

#![forbid(unsafe_code)]

use core::fmt;

use gndli_core::AlignedVpn;
use gndli_sleigh::ExecutionFidelity;
use serde::{Deserialize, Serialize};

use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFault, TranslationPerms,
    TranslationResult,
};
use crate::trust::{AccessKind, SecurityState};

const PAGE_SIZE_4K: u64 = AlignedVpn::PAGE_SIZE;
const MIN_PAGE_SIZE: u64 = 1;
const STAGE_ONE: u8 = 1;
const STAGE_TWO: u8 = 2;
const DEFAULT_STAGE2_PRIV_LEVEL: u8 = 0;

/// Physical memory interface consumed by page-table walkers (blanket-implemented for all
/// [`PhysMem`] types, including `dyn PhysMem`).
// PUBLIC-SDK: generic page-walk memory trait exported for custom two-stage MMU callers.
pub trait PageWalkMemory: PhysMem {}

impl<T: PhysMem + ?Sized> PageWalkMemory for T {}

/// Distinguishes Stage-2 faults raised during a Stage-1 descriptor walk from final leaf faults.
// PUBLIC-SDK: two-stage fault phase descriptor inspected by hypervisor MMU callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Stage2FaultPhase {
    /// Fault occurred while translating a Stage-1 page-table descriptor (`S1PTW`).
    Stage1Walk,
    /// Fault occurred while translating the final Stage-1 output IPA.
    Leaf,
}

/// Recorded Stage-2 translation fault captured by [`Stage2WalkMem`].
// PUBLIC-SDK: structured Stage-2 walk fault payload returned by Stage2WalkMem.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stage2WalkFault {
    /// Exact faulting guest-physical / intermediate-physical address (IPA).
    pub ipa: u64,
    /// Access kind used during the failing Stage-1 descriptor access.
    pub access: AccessKind,
    /// Underlying fault reported by the Stage-2 translator (normalized to `stage = 2`).
    pub fault: TranslationFault,
}

/// Rich fault returned by [`TwoStageTranslator::translate_detailed`].
// PUBLIC-SDK: detailed two-stage fault preserving original GVA, IPA, and Stage-2 phase.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
#[error("{fault}")]
pub struct TwoStageFault {
    /// Normalized translation fault (`stage == 1` or `stage == 2`).
    pub fault: TranslationFault,
    /// Faulting IPA when `fault.stage == 2` (`None` for Stage-1 faults).
    pub ipa: Option<u64>,
    /// Stage-2 fault phase when `fault.stage == 2` (`None` for Stage-1 faults).
    pub s2_phase: Option<Stage2FaultPhase>,
    /// Stage-2 descriptor access kind when `s2_phase == Some(Stage2FaultPhase::Stage1Walk)`.
    pub s2_walk_access: Option<AccessKind>,
    /// Original guest virtual address requested by the caller.
    pub gva: u64,
}

impl TwoStageFault {
    /// Construct a Stage-1 [`TwoStageFault`].
    #[must_use]
    pub fn stage1(gva: u64, mut fault: TranslationFault) -> Self {
        fault.stage = STAGE_ONE;
        Self {
            fault,
            ipa: None,
            s2_phase: None,
            s2_walk_access: None,
            gva,
        }
    }

    /// Construct a Stage-2 [`TwoStageFault`] triggered while reading a Stage-1 descriptor.
    #[must_use]
    pub fn stage2_walk(gva: u64, ipa: u64, inner: TranslationFault) -> Self {
        Self::stage2_walk_with_access(gva, ipa, AccessKind::Read, inner)
    }

    /// Construct a Stage-2 [`TwoStageFault`] triggered during a Stage-1 descriptor access with
    /// explicit [`AccessKind`] (e.g. [`AccessKind::Write`] for hardware `A`/`D` updates).
    #[must_use]
    pub fn stage2_walk_with_access(
        gva: u64,
        ipa: u64,
        access: AccessKind,
        inner: TranslationFault,
    ) -> Self {
        let fault = TranslationFault::s2(
            ipa,
            inner.kind,
            inner.level,
            format!(
                "stage-2 walk (S1PTW, {access:?}) at IPA {ipa:#x} (GVA {gva:#x}): {}",
                inner.detail
            ),
        );
        Self {
            fault,
            ipa: Some(ipa),
            s2_phase: Some(Stage2FaultPhase::Stage1Walk),
            s2_walk_access: Some(access),
            gva,
        }
    }

    /// Construct a Stage-2 [`TwoStageFault`] triggered while translating the final leaf IPA.
    #[must_use]
    pub fn stage2_leaf(gva: u64, ipa: u64, inner: TranslationFault) -> Self {
        let fault = TranslationFault::s2(
            ipa,
            inner.kind,
            inner.level,
            format!(
                "stage-2 leaf at IPA {ipa:#x} (GVA {gva:#x}): {}",
                inner.detail
            ),
        );
        Self {
            fault,
            ipa: Some(ipa),
            s2_phase: Some(Stage2FaultPhase::Leaf),
            s2_walk_access: None,
            gva,
        }
    }

    /// Return `true` when this fault originated in Stage-2 translation.
    #[must_use]
    pub const fn is_stage2(&self) -> bool {
        self.fault.stage == STAGE_TWO
    }

    /// Return `true` when this fault originated during final Stage-2 leaf IPA translation.
    #[must_use]
    pub const fn is_stage2_leaf_fault(&self) -> bool {
        matches!(self.s2_phase, Some(Stage2FaultPhase::Leaf))
    }

    /// Return `true` when this fault originated during a Stage-1 page-table walk (`S1PTW`).
    #[must_use]
    pub const fn is_stage1_walk_fault(&self) -> bool {
        matches!(self.s2_phase, Some(Stage2FaultPhase::Stage1Walk))
    }
}

struct BorrowedWalkMem<'b, M: PageWalkMemory + ?Sized>(&'b mut M);

impl<M: PageWalkMemory + ?Sized> PhysMem for BorrowedWalkMem<'_, M> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        self.0.read_phys(paddr, buf)
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        self.0.write_phys(paddr, data)
    }
}

/// [`PageWalkMemory`] / [`PhysMem`] adapter translating every Stage-1 descriptor access
/// through a Stage-2 [`AddressTranslator`] before touching host physical memory `mem`.
///
/// Descriptor reads use [`AccessKind::Read`]; descriptor writes (such as hardware `A`/`D`
/// updates) use [`AccessKind::Write`]. Any Stage-2 fault is latched in [`Self::fault`] and
/// returned to the Stage-1 walker as an error string so the walk terminates immediately.
// PUBLIC-SDK: reusable Stage-2-backed page-walk memory adapter for two-stage MMUs.
pub struct Stage2WalkMem<'a, S2: AddressTranslator, M: PageWalkMemory + ?Sized> {
    stage2: &'a mut S2,
    mem: &'a mut M,
    priv_level: u8,
    security: SecurityState,
    last_fault: Option<Stage2WalkFault>,
    walk_reads: u64,
    walk_writes: u64,
}

impl<S2: AddressTranslator, M: PageWalkMemory + ?Sized> fmt::Debug for Stage2WalkMem<'_, S2, M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stage2WalkMem")
            .field("priv_level", &self.priv_level)
            .field("security", &self.security)
            .field("walk_reads", &self.walk_reads)
            .field("walk_writes", &self.walk_writes)
            .field("has_fault", &self.last_fault.is_some())
            .finish()
    }
}

impl<'a, S2: AddressTranslator, M: PageWalkMemory + ?Sized> Stage2WalkMem<'a, S2, M> {
    /// Wrap `stage2` and backing host memory `mem` for a Stage-1 page-table walk.
    #[must_use]
    pub fn new(
        stage2: &'a mut S2,
        mem: &'a mut M,
        priv_level: u8,
        security: SecurityState,
    ) -> Self {
        Self {
            stage2,
            mem,
            priv_level,
            security,
            last_fault: None,
            walk_reads: 0,
            walk_writes: 0,
        }
    }

    /// Borrow the first latched Stage-2 walk fault, if any.
    #[must_use]
    pub const fn fault(&self) -> Option<&Stage2WalkFault> {
        self.last_fault.as_ref()
    }

    /// Consume and return the latched Stage-2 walk fault, if any.
    #[must_use]
    pub fn take_fault(&mut self) -> Option<Stage2WalkFault> {
        self.last_fault.take()
    }

    /// Return the number of Stage-2 descriptor read translations attempted.
    #[must_use]
    pub const fn walk_reads(&self) -> u64 {
        self.walk_reads
    }

    /// Return the number of Stage-2 descriptor write translations attempted.
    #[must_use]
    pub const fn walk_writes(&self) -> u64 {
        self.walk_writes
    }

    fn translate_gpa(&mut self, gpa: u64, access: AccessKind) -> Result<TranslationResult, String> {
        let req = TranslateRequest {
            vaddr: gpa,
            kind: access,
            priv_level: self.priv_level,
            security: self.security,
        };
        let mut backing = BorrowedWalkMem(self.mem);
        match self.stage2.translate(req, &mut backing) {
            Ok(res) => Ok(res),
            Err(mut fault) => {
                fault.stage = STAGE_TWO;
                fault.vaddr = gpa;
                let msg = format!("stage-2 walk fault at IPA {gpa:#x}: {fault}");
                if self.last_fault.is_none() {
                    self.last_fault = Some(Stage2WalkFault {
                        ipa: gpa,
                        access,
                        fault,
                    });
                }
                Err(msg)
            }
        }
    }
}

impl<S2: AddressTranslator, M: PageWalkMemory + ?Sized> PhysMem for Stage2WalkMem<'_, S2, M> {
    fn read_phys(&mut self, gpa: u64, buf: &mut [u8]) -> Result<(), String> {
        let mut offset = 0usize;
        while offset < buf.len() {
            let cur_gpa = gpa
                .checked_add(offset as u64)
                .ok_or_else(|| format!("stage-2 walk GPA overflow at {gpa:#x}+{offset}"))?;
            self.walk_reads = self.walk_reads.saturating_add(1);
            let res = self.translate_gpa(cur_gpa, AccessKind::Read)?;
            let page_size = res.page_size.max(MIN_PAGE_SIZE);
            let page_rem = page_size - (res.paddr % page_size);
            let take = ((buf.len() - offset) as u64).min(page_rem) as usize;
            self.mem
                .read_phys(res.paddr, &mut buf[offset..offset + take])?;
            offset += take;
        }
        Ok(())
    }

    fn write_phys(&mut self, gpa: u64, data: &[u8]) -> Result<(), String> {
        let mut offset = 0usize;
        while offset < data.len() {
            let cur_gpa = gpa
                .checked_add(offset as u64)
                .ok_or_else(|| format!("stage-2 walk GPA overflow at {gpa:#x}+{offset}"))?;
            self.walk_writes = self.walk_writes.saturating_add(1);
            let res = self.translate_gpa(cur_gpa, AccessKind::Write)?;
            let page_size = res.page_size.max(MIN_PAGE_SIZE);
            let page_rem = page_size - (res.paddr % page_size);
            let take = ((data.len() - offset) as u64).min(page_rem) as usize;
            self.mem
                .write_phys(res.paddr, &data[offset..offset + take])?;
            offset += take;
        }
        Ok(())
    }
}

/// Combine Stage-1 and Stage-2 [`TranslationPerms`] by strict intersection.
#[must_use]
pub const fn combine_two_stage_perms(
    stage1: TranslationPerms,
    stage2: TranslationPerms,
) -> TranslationPerms {
    stage1.intersection(stage2)
}

#[derive(Serialize, Deserialize)]
struct TwoStageWire {
    stage1: Vec<u8>,
    stage2: Vec<u8>,
    stage1_enabled: bool,
    stage2_enabled: bool,
    stage2_priv_level: u8,
}

/// Generic composable two-stage (`GVA -> GPA -> HPA`) address translator.
///
/// Wraps any Stage-1 translator `S1` and Stage-2 translator `S2`, translating every Stage-1
/// page-table descriptor fetch through [`Stage2WalkMem`] and then translating the resulting
/// leaf IPA through `S2`.
// PUBLIC-SDK: generic two-stage MMU translator backing RISC-V H-ext, AMD SVM NPT, and Intel VMX EPT.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TwoStageTranslator<S1, S2> {
    /// Stage-1 (guest VA -> guest PA / IPA) translator.
    pub stage1: S1,
    /// Stage-2 (guest PA / IPA -> host PA) translator.
    pub stage2: S2,
    /// When `false`, Stage-1 is bypassed (`GVA == GPA`).
    pub stage1_enabled: bool,
    /// When `false`, Stage-2 is bypassed (`GPA == HPA`).
    pub stage2_enabled: bool,
    /// Privilege level passed into Stage-2 requests (`0` = user, matching RISC-V G-stage and
    /// AMD SVM NPT rules where all guest accesses are checked with `U=1`).
    pub stage2_priv_level: u8,
}

impl<S1, S2> TwoStageTranslator<S1, S2> {
    /// Construct a new [`TwoStageTranslator`] with both stages enabled and user-level (`0`)
    /// Stage-2 permission checks.
    #[must_use]
    pub const fn new(stage1: S1, stage2: S2) -> Self {
        Self {
            stage1,
            stage2,
            stage1_enabled: true,
            stage2_enabled: true,
            stage2_priv_level: DEFAULT_STAGE2_PRIV_LEVEL,
        }
    }

    /// Override the privilege level passed into Stage-2 requests.
    #[must_use]
    pub const fn with_stage2_priv_level(mut self, priv_level: u8) -> Self {
        self.stage2_priv_level = priv_level;
        self
    }

    /// Enable or disable Stage-1 translation.
    pub const fn set_stage1_enabled(&mut self, enabled: bool) {
        self.stage1_enabled = enabled;
    }

    /// Enable or disable Stage-2 translation.
    pub const fn set_stage2_enabled(&mut self, enabled: bool) {
        self.stage2_enabled = enabled;
    }

    /// Return `true` when Stage-1 translation is enabled.
    #[must_use]
    pub const fn is_stage1_enabled(&self) -> bool {
        self.stage1_enabled
    }

    /// Return `true` when Stage-2 translation is enabled.
    #[must_use]
    pub const fn is_stage2_enabled(&self) -> bool {
        self.stage2_enabled
    }
}

impl<S1: AddressTranslator, S2: AddressTranslator> TwoStageTranslator<S1, S2> {
    /// Translate `req` through active Stage-1 and Stage-2 translators, returning full
    /// [`TwoStageFault`] metadata (including exact IPA and walk-vs-leaf phase) on error.
    pub fn translate_detailed(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TwoStageFault> {
        if !self.stage1_enabled && !self.stage2_enabled {
            return Ok(TranslationResult {
                paddr: req.vaddr,
                perms: TranslationPerms::READ
                    | TranslationPerms::WRITE
                    | TranslationPerms::EXEC
                    | TranslationPerms::USER,
                security: req.security,
                page_size: PAGE_SIZE_4K,
                global: true,
            });
        }
        if !self.stage1_enabled {
            let s2_req = TranslateRequest {
                vaddr: req.vaddr,
                kind: req.kind,
                priv_level: self.stage2_priv_level,
                security: req.security,
            };
            return self
                .stage2
                .translate(s2_req, mem)
                .map_err(|fault| TwoStageFault::stage2_leaf(req.vaddr, req.vaddr, fault));
        }
        if !self.stage2_enabled {
            return self
                .stage1
                .translate(req, mem)
                .map_err(|fault| TwoStageFault::stage1(req.vaddr, fault));
        }

        let s1_res = {
            let mut walk_mem =
                Stage2WalkMem::new(&mut self.stage2, mem, self.stage2_priv_level, req.security);
            match self.stage1.translate(req, &mut walk_mem) {
                Ok(res) => res,
                Err(s1_fault) => {
                    if let Some(walk_fault) = walk_mem.take_fault() {
                        return Err(TwoStageFault::stage2_walk_with_access(
                            req.vaddr,
                            walk_fault.ipa,
                            walk_fault.access,
                            walk_fault.fault,
                        ));
                    }
                    return Err(TwoStageFault::stage1(req.vaddr, s1_fault));
                }
            }
        };

        let ipa = s1_res.paddr;
        let s2_req = TranslateRequest {
            vaddr: ipa,
            kind: req.kind,
            priv_level: self.stage2_priv_level,
            security: s1_res.security,
        };
        let s2_res = self
            .stage2
            .translate(s2_req, mem)
            .map_err(|fault| TwoStageFault::stage2_leaf(req.vaddr, ipa, fault))?;

        Ok(TranslationResult {
            paddr: s2_res.paddr,
            perms: combine_two_stage_perms(s1_res.perms, s2_res.perms),
            security: s2_res.security,
            page_size: s1_res.page_size.min(s2_res.page_size),
            global: s1_res.global && s2_res.global,
        })
    }

    /// Invalidate only Stage-1 TLB entries.
    pub fn invalidate_stage1(&mut self) {
        self.stage1.invalidate_all();
    }

    /// Invalidate only Stage-2 TLB entries.
    pub fn invalidate_stage2(&mut self) {
        self.stage2.invalidate_all();
    }
}

impl<S1: AddressTranslator, S2: AddressTranslator> AddressTranslator
    for TwoStageTranslator<S1, S2>
{
    fn translate(
        &mut self,
        req: TranslateRequest,
        mem: &mut dyn PhysMem,
    ) -> Result<TranslationResult, TranslationFault> {
        self.translate_detailed(req, mem).map_err(|err| err.fault)
    }

    fn invalidate_va(&mut self, vpn: AlignedVpn) {
        self.stage1.invalidate_va(vpn);
    }

    fn invalidate_all(&mut self) {
        self.stage1.invalidate_all();
        self.stage2.invalidate_all();
    }

    fn fidelity(&self) -> ExecutionFidelity {
        self.stage1.fidelity().max(self.stage2.fidelity())
    }

    fn snapshot(&self) -> Result<Vec<u8>, String> {
        let wire = TwoStageWire {
            stage1: self.stage1.snapshot()?,
            stage2: self.stage2.snapshot()?,
            stage1_enabled: self.stage1_enabled,
            stage2_enabled: self.stage2_enabled,
            stage2_priv_level: self.stage2_priv_level,
        };
        postcard::to_allocvec(&wire).map_err(|err| err.to_string())
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        let (wire, trailing): (TwoStageWire, &[u8]) =
            postcard::take_from_bytes(data).map_err(|err| err.to_string())?;
        if !trailing.is_empty() {
            return Err("trailing bytes in TwoStageTranslator snapshot".to_string());
        }
        self.stage1.restore(&wire.stage1)?;
        self.stage2.restore(&wire.stage2)?;
        self.stage1_enabled = wire.stage1_enabled;
        self.stage2_enabled = wire.stage2_enabled;
        self.stage2_priv_level = wire.stage2_priv_level;
        Ok(())
    }
}
