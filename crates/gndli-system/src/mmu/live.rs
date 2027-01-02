//! Zero-`unsafe` [`gndli_emu::VaTranslator`] adapters bridging [`X86Paging`],
//! [`Aarch64Vmsa`], and [`RiscvSv`] (including PMP) into live [`crate::Chip`] execution.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_core::{AddressSpaceId, AlignedVpn, MmuMode};
use gndli_emu::{
    MemFaultKind, PhysReadCallback, PhysWriteCallback, VaAccess, VaTranslation, VaTranslator,
};

use crate::mmu::aarch64_vmsa::{Aarch64Vmsa, FSC_CLASS_MASK, FSC_CLASS_PERMISSION};
use crate::mmu::armv7_lpae::Armv7LpaeMmu;
use crate::mmu::armv7_vmsa::Armv7Mmu;
use crate::mmu::riscv_sv::{RiscvSv, SvMode};
use crate::mmu::x86_paging::{CR0_PG, X86Paging};
use crate::mmu::{
    AddressTranslator, PhysMem, TranslateRequest, TranslationFaultKind, TranslationPerms,
};
use crate::priv_guard::mmu_mode_for;
use crate::trust::{AccessKind, SecurityState};

const SNAP_TAG_X86: u8 = 1;
const SNAP_TAG_AARCH64: u8 = 2;
const SNAP_TAG_RISCV: u8 = 3;
const SNAP_TAG_ARMV7: u8 = 4;
const SNAP_TAG_ARMV7_LPAE: u8 = 5;

/// Snapshot of a [`ChipTranslator`]'s enable bit and paging digests read under a single lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PagingStatus {
    pub(crate) enabled: bool,
    pub(crate) token: u64,
    pub(crate) code_token: u64,
}

const A64_FAULT_FSC_MASK: u64 = 0x3f;
const A64_FAULT_VALID_BIT: u64 = 1 << 6;
const A64_FAULT_STAGE2_BIT: u64 = 1 << 7;
const A64_FAULT_S1PTW_BIT: u64 = 1 << 8;
const A64_FAULT_HAS_FIPA_BIT: u64 = 1 << 9;
const A64_FAULT_ACCESS_SHIFT: u32 = 10;
const A64_FAULT_ACCESS_MASK: u64 = 0x3;
/// 4 KiB-aligned faulting IPA mask covering `IPA[51:12]` (up to 52-bit IPA).
const A64_FAULT_FIPA_PAGE_MASK: u64 = 0x000f_ffff_ffff_f000;

/// Lock-free record of the most recent AArch64 VMSAv8-64 translation fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct A64FaultRecord {
    /// Encoded 6-bit `DFSC`/`IFSC` (`ESR_ELx.ISS[5:0]`).
    pub(crate) fsc: u8,
    /// `true` when the fault originated in Stage-2 translation.
    pub(crate) stage2: bool,
    /// `true` when a Stage-2 fault occurred during a Stage-1 translation table walk.
    pub(crate) s1ptw: bool,
    /// 4 KiB-aligned faulting IPA (`IPA[51:12] << 12`) when recorded for a Stage-2 fault.
    pub(crate) fipa: Option<u64>,
    /// Access direction that triggered the translation fault, if recorded.
    pub(crate) access: Option<VaAccess>,
}

impl A64FaultRecord {
    const fn pack(self) -> u64 {
        let mut raw = (self.fsc as u64 & A64_FAULT_FSC_MASK) | A64_FAULT_VALID_BIT;
        if self.stage2 {
            raw |= A64_FAULT_STAGE2_BIT;
        }
        if self.s1ptw {
            raw |= A64_FAULT_S1PTW_BIT;
        }
        if let Some(ipa) = self.fipa {
            raw |= A64_FAULT_HAS_FIPA_BIT | (ipa & A64_FAULT_FIPA_PAGE_MASK);
        }
        let acc = match self.access {
            None => 0u64,
            Some(VaAccess::Read) => 1u64,
            Some(VaAccess::Write) => 2u64,
            Some(VaAccess::Exec) => 3u64,
        };
        raw | (acc << A64_FAULT_ACCESS_SHIFT)
    }

    const fn unpack(raw: u64) -> Option<Self> {
        if (raw & A64_FAULT_VALID_BIT) == 0 {
            return None;
        }
        let access = match (raw >> A64_FAULT_ACCESS_SHIFT) & A64_FAULT_ACCESS_MASK {
            1 => Some(VaAccess::Read),
            2 => Some(VaAccess::Write),
            3 => Some(VaAccess::Exec),
            _ => None,
        };
        let fipa = if (raw & A64_FAULT_HAS_FIPA_BIT) != 0 {
            Some(raw & A64_FAULT_FIPA_PAGE_MASK)
        } else {
            None
        };
        Some(Self {
            fsc: (raw & A64_FAULT_FSC_MASK) as u8,
            stage2: (raw & A64_FAULT_STAGE2_BIT) != 0,
            s1ptw: (raw & A64_FAULT_S1PTW_BIT) != 0,
            fipa,
            access,
        })
    }
}

/// Shared lock-free execution privilege and security context mirrored by [`crate::Chip`].
#[derive(Debug)]
pub struct MmuExecCtx {
    priv_level: AtomicU8,
    security: AtomicU32,
    ram_space: AtomicU32,
    last_a64_fault: AtomicU64,
}

impl Default for MmuExecCtx {
    fn default() -> Self {
        Self::new(1, SecurityState::NonSecure)
    }
}

impl MmuExecCtx {
    /// Create a new context initialized to `(priv_level, security)`.
    #[must_use]
    pub const fn new(priv_level: u8, security: SecurityState) -> Self {
        Self {
            priv_level: AtomicU8::new(priv_level),
            security: AtomicU32::new(encode_security(security)),
            ram_space: AtomicU32::new(0),
            last_a64_fault: AtomicU64::new(0),
        }
    }

    /// Record the most recent AArch64 VMSAv8-64 translation fault atomically.
    pub(crate) fn set_last_a64_fault(&self, rec: A64FaultRecord) {
        self.last_a64_fault.store(rec.pack(), Ordering::Release);
    }

    /// Clear any stale recorded AArch64 translation fault when a later translation succeeds.
    pub(crate) fn clear_last_a64_fault(&self) {
        if self.last_a64_fault.load(Ordering::Relaxed) != 0 {
            self.last_a64_fault.store(0, Ordering::Release);
        }
    }

    /// Return the most recent recorded AArch64 translation fault without consuming it.
    #[must_use]
    pub(crate) fn peek_last_a64_fault(&self) -> Option<A64FaultRecord> {
        A64FaultRecord::unpack(self.last_a64_fault.load(Ordering::Acquire))
    }

    /// Consume and return the most recent recorded AArch64 translation fault, if any.
    #[must_use]
    pub(crate) fn take_last_a64_fault(&self) -> Option<A64FaultRecord> {
        A64FaultRecord::unpack(self.last_a64_fault.swap(0, Ordering::AcqRel))
    }

    /// Configure the default RAM [`AddressSpaceId`] translated by this context (other spaces,
    /// such as RISC-V `csreg`, bypass page-table walks).
    pub fn set_ram_space(&self, space: AddressSpaceId) {
        self.ram_space.store(u32::from(space.0), Ordering::Relaxed);
    }

    /// Return the configured default RAM address space raw ID.
    #[must_use]
    pub fn ram_space(&self) -> u32 {
        self.ram_space.load(Ordering::Relaxed)
    }

    /// Update the active privilege level and security state.
    pub fn set(&self, priv_level: u8, security: SecurityState) {
        self.priv_level.store(priv_level, Ordering::Relaxed);
        self.security
            .store(encode_security(security), Ordering::Relaxed);
    }

    /// Return the canonical [`MmuMode`] (`0..16`) for the currently mirrored `(priv, security)`.
    #[must_use]
    pub fn mmu_mode(&self) -> MmuMode {
        let (priv_level, security) = self.load();
        mmu_mode_for(priv_level, security)
    }

    fn load(&self) -> (u8, SecurityState) {
        (
            self.priv_level.load(Ordering::Relaxed),
            decode_security(self.security.load(Ordering::Relaxed)),
        )
    }
}

const fn encode_security(s: SecurityState) -> u32 {
    match s {
        SecurityState::NonSecure => 0,
        SecurityState::Secure => 1,
        SecurityState::Root => 2,
        SecurityState::Realm => 3,
        SecurityState::TrustDomain(id) => 0x0001_0000 | (id as u32),
    }
}

const fn decode_security(raw: u32) -> SecurityState {
    match raw {
        0 => SecurityState::NonSecure,
        1 => SecurityState::Secure,
        2 => SecurityState::Root,
        3 => SecurityState::Realm,
        other => SecurityState::TrustDomain((other & 0xffff) as u16),
    }
}

struct ClosurePhys<'a> {
    read: PhysReadCallback<'a>,
    write: PhysWriteCallback<'a>,
}

impl PhysMem for ClosurePhys<'_> {
    fn read_phys(&mut self, paddr: u64, buf: &mut [u8]) -> Result<(), String> {
        (self.read)(paddr, buf).map_err(|k| k.to_string())
    }

    fn write_phys(&mut self, paddr: u64, data: &[u8]) -> Result<(), String> {
        (self.write)(paddr, data).map_err(|k| k.to_string())
    }
}

const fn va_to_access_kind(access: VaAccess) -> AccessKind {
    match access {
        VaAccess::Read => AccessKind::Read,
        VaAccess::Write => AccessKind::Write,
        VaAccess::Exec => AccessKind::Exec,
    }
}

const fn map_fault_kind(kind: TranslationFaultKind, access: VaAccess) -> MemFaultKind {
    match kind {
        TranslationFaultKind::PermissionDenied
        | TranslationFaultKind::SecurityViolation
        | TranslationFaultKind::PmpFault => MemFaultKind::PermissionDenied,
        TranslationFaultKind::NonCanonical
        | TranslationFaultKind::TranslationLevel(_)
        | TranslationFaultKind::ReservedBit
        | TranslationFaultKind::MisalignedSuperpage
        | TranslationFaultKind::AccessFlag
        | TranslationFaultKind::AddressSize
        | TranslationFaultKind::ExternalAbort
        | TranslationFaultKind::Stage2Fault
        | TranslationFaultKind::Disabled => {
            let _ = access; // HYGIENE: keep signature uniform with permission mapping
            MemFaultKind::Unmapped
        }
    }
}

fn run_translate<T: AddressTranslator>(
    inner: &Mutex<T>,
    ctx: &MmuExecCtx,
    vaddr: u64,
    access: VaAccess,
    phys_read: PhysReadCallback<'_>,
    phys_write: PhysWriteCallback<'_>,
) -> Result<VaTranslation, MemFaultKind> {
    let (priv_level, security) = ctx.load();
    let req = TranslateRequest {
        vaddr,
        kind: va_to_access_kind(access),
        priv_level,
        security,
    };
    let mut mem = ClosurePhys {
        read: phys_read,
        write: phys_write,
    };
    let mut guard = inner.lock().map_err(|_| MemFaultKind::PermissionDenied)?;
    match guard.translate(req, &mut mem) {
        Ok(res) => Ok(VaTranslation {
            paddr: res.paddr,
            page_size: res.page_size.max(4096),
            writable: res.perms.contains(TranslationPerms::WRITE),
            executable: res.perms.contains(TranslationPerms::EXEC),
        }),
        Err(fault) => Err(map_fault_kind(fault.kind, access)),
    }
}

/// Live [`VaTranslator`] adapter wrapping `Arc<Mutex<X86Paging>>`.
#[derive(Clone, Debug)]
pub struct X86VaTranslator {
    /// Underlying `x86_64` paging unit.
    pub inner: Arc<Mutex<X86Paging>>,
    /// Shared privilege/security context.
    pub ctx: Arc<MmuExecCtx>,
}

impl X86VaTranslator {
    /// Wrap `inner` with a fresh default [`MmuExecCtx`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<X86Paging>>) -> Self {
        Self {
            inner,
            ctx: Arc::new(MmuExecCtx::default()),
        }
    }
}

impl VaTranslator for X86VaTranslator {
    fn is_enabled(&self) -> bool {
        self.inner.lock().is_ok_and(|g| (g.cr0 & CR0_PG) != 0)
    }

    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if u32::from(space.0) != self.ctx.ram_space() {
            return Ok(VaTranslation {
                paddr: vaddr,
                page_size: 4096,
                writable: true,
                executable: false,
            });
        }
        run_translate(&self.inner, &self.ctx, vaddr, access, phys_read, phys_write)
    }
}

/// Live [`VaTranslator`] adapter wrapping `Arc<Mutex<Aarch64Vmsa>>`.
#[derive(Clone, Debug)]
pub struct Aarch64VaTranslator {
    /// Underlying VMSAv8-64 MMU.
    pub inner: Arc<Mutex<Aarch64Vmsa>>,
    /// Shared privilege/security context.
    pub ctx: Arc<MmuExecCtx>,
}

impl Aarch64VaTranslator {
    /// Wrap `inner` with a fresh default [`MmuExecCtx`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<Aarch64Vmsa>>) -> Self {
        Self {
            inner,
            ctx: Arc::new(MmuExecCtx::default()),
        }
    }
}

impl VaTranslator for Aarch64VaTranslator {
    fn is_enabled(&self) -> bool {
        self.inner
            .lock()
            .is_ok_and(|g| g.s1_enabled || g.s2_enabled)
    }

    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if u32::from(space.0) != self.ctx.ram_space() {
            return Ok(VaTranslation {
                paddr: vaddr,
                page_size: 4096,
                writable: true,
                executable: false,
            });
        }
        let (priv_level, security) = self.ctx.load();
        let req = TranslateRequest {
            vaddr,
            kind: va_to_access_kind(access),
            priv_level,
            security,
        };
        let mut mem = ClosurePhys {
            read: phys_read,
            write: phys_write,
        };
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| MemFaultKind::PermissionDenied)?;
        match guard.translate_detailed(req, &mut mem) {
            Ok(res) => {
                self.ctx.clear_last_a64_fault();
                Ok(VaTranslation {
                    paddr: res.paddr,
                    page_size: res.page_size.max(4096),
                    writable: res.perms.contains(TranslationPerms::WRITE),
                    executable: res.perms.contains(TranslationPerms::EXEC),
                })
            }
            Err(detail) => {
                let stage2 = detail.fault.stage == 2;
                self.ctx.set_last_a64_fault(A64FaultRecord {
                    fsc: detail.fsc,
                    stage2,
                    s1ptw: detail.s1ptw,
                    fipa: detail.fipa,
                    access: Some(access),
                });
                if stage2 && (detail.fsc & FSC_CLASS_MASK) == FSC_CLASS_PERMISSION {
                    Err(MemFaultKind::PermissionDenied)
                } else {
                    Err(map_fault_kind(detail.fault.kind, access))
                }
            }
        }
    }
}

/// Live [`VaTranslator`] adapter wrapping `Arc<Mutex<RiscvSv>>` (including PMP enforcement).
#[derive(Clone, Debug)]
pub struct RiscvVaTranslator {
    /// Underlying RISC-V Sv39/Sv48/Sv57 + PMP MMU.
    pub inner: Arc<Mutex<RiscvSv>>,
    /// Shared privilege/security context.
    pub ctx: Arc<MmuExecCtx>,
}

impl RiscvVaTranslator {
    /// Wrap `inner` with a fresh default [`MmuExecCtx`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<RiscvSv>>) -> Self {
        Self {
            inner,
            ctx: Arc::new(MmuExecCtx::default()),
        }
    }
}

impl VaTranslator for RiscvVaTranslator {
    fn is_enabled(&self) -> bool {
        self.inner.lock().is_ok_and(|g| {
            g.enforce_pmp || matches!(g.mode(), Some(SvMode::Sv39 | SvMode::Sv48 | SvMode::Sv57))
        })
    }

    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if u32::from(space.0) != self.ctx.ram_space() {
            return Ok(VaTranslation {
                paddr: vaddr,
                page_size: 4096,
                writable: true,
                executable: false,
            });
        }
        run_translate(&self.inner, &self.ctx, vaddr, access, phys_read, phys_write)
    }
}

/// Live [`VaTranslator`] adapter wrapping `Arc<Mutex<Armv7Mmu>>` (ARMv7 short-descriptor).
#[derive(Clone, Debug)]
pub struct Armv7VaTranslator {
    /// Underlying ARMv7-A short-descriptor MMU.
    pub inner: Arc<Mutex<Armv7Mmu>>,
    /// Shared privilege/security context.
    pub ctx: Arc<MmuExecCtx>,
}

impl Armv7VaTranslator {
    /// Wrap `inner` with a fresh default [`MmuExecCtx`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<Armv7Mmu>>) -> Self {
        Self {
            inner,
            ctx: Arc::new(MmuExecCtx::default()),
        }
    }
}

impl VaTranslator for Armv7VaTranslator {
    fn is_enabled(&self) -> bool {
        self.inner.lock().is_ok_and(|g| g.is_enabled())
    }

    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if u32::from(space.0) != self.ctx.ram_space() {
            return Ok(VaTranslation {
                paddr: vaddr,
                page_size: 4096,
                writable: true,
                executable: false,
            });
        }
        run_translate(&self.inner, &self.ctx, vaddr, access, phys_read, phys_write)
    }
}

/// Live [`VaTranslator`] adapter wrapping `Arc<Mutex<Armv7LpaeMmu>>` (ARMv7-A 3-level LPAE).
#[derive(Clone, Debug)]
pub struct Armv7LpaeVaTranslator {
    /// Underlying ARMv7-A LPAE MMU.
    pub inner: Arc<Mutex<Armv7LpaeMmu>>,
    /// Shared privilege/security context.
    pub ctx: Arc<MmuExecCtx>,
}

impl Armv7LpaeVaTranslator {
    /// Wrap `inner` with a fresh default [`MmuExecCtx`].
    #[must_use]
    pub fn new(inner: Arc<Mutex<Armv7LpaeMmu>>) -> Self {
        Self {
            inner,
            ctx: Arc::new(MmuExecCtx::default()),
        }
    }
}

impl VaTranslator for Armv7LpaeVaTranslator {
    fn is_enabled(&self) -> bool {
        self.inner
            .lock()
            .is_ok_and(|g| g.is_enabled() && g.is_lpae_enabled())
    }

    fn translate(
        &self,
        space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        if u32::from(space.0) != self.ctx.ram_space() {
            return Ok(VaTranslation {
                paddr: vaddr,
                page_size: 4096,
                writable: true,
                executable: false,
            });
        }
        run_translate(&self.inner, &self.ctx, vaddr, access, phys_read, phys_write)
    }
}

/// Tagged live MMU handle attached to a [`crate::Chip`] via `Chip::set_translator`.
#[derive(Clone, Debug)]
pub enum ChipTranslator {
    /// `x86_64` 4/5-level paging adapter.
    X86(Arc<X86VaTranslator>),
    /// AArch64 VMSAv8-64 Stage-1/Stage-2 adapter.
    Aarch64(Arc<Aarch64VaTranslator>),
    /// RISC-V Sv39/Sv48/Sv57 + PMP adapter.
    Riscv(Arc<RiscvVaTranslator>),
    /// ARMv7-A short-descriptor 2-level MMU adapter.
    Armv7(Arc<Armv7VaTranslator>),
    /// ARMv7-A 3-level LPAE MMU adapter.
    Armv7Lpae(Arc<Armv7LpaeVaTranslator>),
}

impl ChipTranslator {
    /// Wrap a shared `Arc<Mutex<X86Paging>>` for attachment to a [`crate::Chip`].
    #[must_use]
    pub fn from_x86(mmu: Arc<Mutex<X86Paging>>) -> Self {
        Self::X86(Arc::new(X86VaTranslator::new(mmu)))
    }

    /// Wrap a shared `Arc<Mutex<Aarch64Vmsa>>` for attachment to a [`crate::Chip`].
    #[must_use]
    pub fn from_aarch64(mmu: Arc<Mutex<Aarch64Vmsa>>) -> Self {
        Self::Aarch64(Arc::new(Aarch64VaTranslator::new(mmu)))
    }

    /// Wrap a shared `Arc<Mutex<RiscvSv>>` for attachment to a [`crate::Chip`].
    #[must_use]
    pub fn from_riscv(mmu: Arc<Mutex<RiscvSv>>) -> Self {
        Self::Riscv(Arc::new(RiscvVaTranslator::new(mmu)))
    }

    /// Wrap a shared `Arc<Mutex<Armv7Mmu>>` for attachment to a [`crate::Chip`].
    #[must_use]
    pub fn from_armv7(mmu: Arc<Mutex<Armv7Mmu>>) -> Self {
        Self::Armv7(Arc::new(Armv7VaTranslator::new(mmu)))
    }

    /// Wrap a shared `Arc<Mutex<Armv7LpaeMmu>>` for attachment to a [`crate::Chip`].
    #[must_use]
    pub fn from_armv7_lpae(mmu: Arc<Mutex<Armv7LpaeMmu>>) -> Self {
        Self::Armv7Lpae(Arc::new(Armv7LpaeVaTranslator::new(mmu)))
    }

    /// Return the underlying [`VaTranslator`] trait object for `SoftMmu::set_translator`.
    #[must_use]
    pub fn as_va_translator(&self) -> Arc<dyn VaTranslator> {
        match self {
            Self::X86(t) => Arc::clone(t) as Arc<dyn VaTranslator>,
            Self::Aarch64(t) => Arc::clone(t) as Arc<dyn VaTranslator>,
            Self::Riscv(t) => Arc::clone(t) as Arc<dyn VaTranslator>,
            Self::Armv7(t) => Arc::clone(t) as Arc<dyn VaTranslator>,
            Self::Armv7Lpae(t) => Arc::clone(t) as Arc<dyn VaTranslator>,
        }
    }

    /// Return `true` when address translation (or PMP) is active.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.paging_status().enabled
    }

    /// Read `enabled`, `paging_token`, and `code_paging_token` under a single mutex acquisition.
    #[must_use]
    pub(crate) fn paging_status(&self) -> PagingStatus {
        match self {
            Self::X86(t) => t.inner.lock().map_or_else(
                |_poisoned| PagingStatus::default(),
                |g| {
                    let token = g.cr3
                        ^ g.cr0.rotate_left(17)
                        ^ g.cr4.rotate_left(33)
                        ^ g.efer.rotate_left(7);
                    PagingStatus {
                        enabled: (g.cr0 & CR0_PG) != 0,
                        token,
                        code_token: token,
                    }
                },
            ),
            Self::Aarch64(t) => t.inner.lock().map_or_else(
                |_poisoned| PagingStatus::default(),
                |g| {
                    let flags = u64::from(g.s1_enabled)
                        | (u64::from(g.s2_enabled) << 1)
                        | (u64::from(g.asid) << 16)
                        | (u64::from(g.vmid) << 32);
                    let s2_mix = if g.s2_enabled {
                        g.vttbr_el2.rotate_left(41) ^ g.vtcr_el2.rotate_left(53)
                    } else {
                        0
                    };
                    let token = flags
                        ^ g.ttbr0_el1
                        ^ g.ttbr1_el1.rotate_left(13)
                        ^ g.tcr_el1.rotate_left(29)
                        ^ s2_mix;
                    PagingStatus {
                        enabled: g.s1_enabled || g.s2_enabled,
                        token,
                        code_token: token,
                    }
                },
            ),
            Self::Riscv(t) => t.inner.lock().map_or_else(
                |_poisoned| PagingStatus::default(),
                |g| {
                    let token = g.satp
                        ^ (u64::from(g.enforce_pmp) << 1)
                        ^ (u64::from(g.sum) << 2)
                        ^ (u64::from(g.mxr) << 3);
                    let pmp_salt = if g.enforce_pmp {
                        0x9e37_79b9_7f4a_7c15
                    } else {
                        0
                    };
                    let code_token = g.satp.wrapping_mul(0x517c_c1b7_2722_0a95) ^ pmp_salt;
                    PagingStatus {
                        enabled: g.enforce_pmp
                            || matches!(g.mode(), Some(SvMode::Sv39 | SvMode::Sv48 | SvMode::Sv57)),
                        token,
                        code_token,
                    }
                },
            ),
            Self::Armv7(t) => t.inner.lock().map_or_else(
                |_poisoned| PagingStatus::default(),
                |g| {
                    let token = u64::from(g.sctlr)
                        ^ (u64::from(g.ttbr0) << 11)
                        ^ (u64::from(g.ttbr1) << 23)
                        ^ (u64::from(g.ttbcr) << 37)
                        ^ (u64::from(g.dacr) << 17)
                        ^ (u64::from(g.contextidr & 0xff) << 48);
                    PagingStatus {
                        enabled: g.is_enabled(),
                        token,
                        code_token: token,
                    }
                },
            ),
            Self::Armv7Lpae(t) => t.inner.lock().map_or_else(
                |_poisoned| PagingStatus::default(),
                |g| {
                    let token = u64::from(g.sctlr)
                        ^ g.ttbr0.rotate_left(11)
                        ^ g.ttbr1.rotate_left(23)
                        ^ (u64::from(g.ttbcr) << 37)
                        ^ (u64::from(g.mair0) << 17)
                        ^ (u64::from(g.mair1) << 29)
                        ^ (u64::from(g.contextidr) << 41);
                    PagingStatus {
                        enabled: g.is_enabled() && g.is_lpae_enabled(),
                        token,
                        code_token: token,
                    }
                },
            ),
        }
    }

    /// Configure the default RAM [`AddressSpaceId`] for this translator's execution context.
    pub fn set_ram_space(&self, space: AddressSpaceId) {
        match self {
            Self::X86(t) => t.ctx.set_ram_space(space),
            Self::Aarch64(t) => t.ctx.set_ram_space(space),
            Self::Riscv(t) => t.ctx.set_ram_space(space),
            Self::Armv7(t) => t.ctx.set_ram_space(space),
            Self::Armv7Lpae(t) => t.ctx.set_ram_space(space),
        }
    }

    /// Mirror the chip's active privilege level and security state into the adapter.
    pub fn set_exec_ctx(&self, priv_level: u8, security: SecurityState) {
        match self {
            Self::X86(t) => t.ctx.set(priv_level, security),
            Self::Aarch64(t) => t.ctx.set(priv_level, security),
            Self::Riscv(t) => t.ctx.set(priv_level, security),
            Self::Armv7(t) => t.ctx.set(priv_level, security),
            Self::Armv7Lpae(t) => t.ctx.set(priv_level, security),
        }
    }

    /// Return the canonical [`MmuMode`] mirrored in this translator's execution context.
    #[must_use]
    pub fn mmu_mode(&self) -> MmuMode {
        match self {
            Self::X86(t) => t.ctx.mmu_mode(),
            Self::Aarch64(t) => t.ctx.mmu_mode(),
            Self::Riscv(t) => t.ctx.mmu_mode(),
            Self::Armv7(t) => t.ctx.mmu_mode(),
            Self::Armv7Lpae(t) => t.ctx.mmu_mode(),
        }
    }

    /// Disable paging and flush internal TLB entries on the wrapped translator (used by core reset).
    pub(crate) fn disable_paging(&self) {
        match self {
            Self::X86(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.cr0 &= !CR0_PG;
                    g.invalidate_all();
                }
            }
            Self::Aarch64(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.s1_enabled = false;
                    g.s2_enabled = false;
                    g.tlbi_all();
                }
            }
            Self::Riscv(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.satp = 0;
                    g.enforce_pmp = false;
                    g.sfence_vma(None, None);
                }
            }
            Self::Armv7(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.sctlr = 0;
                    g.tlbi_all();
                }
            }
            Self::Armv7Lpae(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.sctlr = 0;
                    g.tlbi_all();
                }
            }
        }
    }

    /// Invalidate cached entries covering the 4 KiB-aligned guest page `vpn`.
    pub fn invalidate_va(&self, vpn: AlignedVpn) {
        let _span = self.invalidate_va_span(vpn);
    }

    /// Invalidate cached entries covering `vpn` and return the largest evicted
    /// `(va_base, page_size)` span (if any entry was cached).
    pub fn invalidate_va_span(&self, vpn: AlignedVpn) -> Option<(u64, u64)> {
        match self {
            Self::X86(t) => match t.inner.lock() {
                Ok(mut g) => g.invlpg_span(vpn.0),
                Err(_p) => None,
            },
            Self::Aarch64(t) => match t.inner.lock() {
                Ok(mut g) => g.tlbi_va_span(vpn.0),
                Err(_p) => None,
            },
            Self::Riscv(t) => match t.inner.lock() {
                Ok(mut g) => g.sfence_vma_span(Some(vpn.0), None),
                Err(_p) => None,
            },
            Self::Armv7(t) => match t.inner.lock() {
                Ok(mut g) => g.tlbi_va_span(vpn.0),
                Err(_p) => None,
            },
            Self::Armv7Lpae(t) => match t.inner.lock() {
                Ok(mut g) => g.tlbi_va_span(vpn.0),
                Err(_p) => None,
            },
        }
    }

    /// Invalidate cached entries matching `(vpn, asid)` (retaining other ASIDs' non-global entries)
    /// and return the largest evicted `(va_base, page_size)` span.
    pub fn invalidate_va_asid_span(&self, vpn: AlignedVpn, asid: u16) -> Option<(u64, u64)> {
        match self {
            Self::Aarch64(t) => match t.inner.lock() {
                Ok(mut g) => g.tlbi_va_asid_span(vpn.0, asid),
                Err(_p) => None,
            },
            Self::Riscv(t) => match t.inner.lock() {
                Ok(mut g) => g.sfence_vma_span(Some(vpn.0), Some(asid)),
                Err(_p) => None,
            },
            _ => self.invalidate_va_span(vpn),
        }
    }

    /// Invalidate non-global architectural TLB entries tagged with `asid`, preserving global kernel
    /// mappings (`TLBI ASIDE1*`, RISC-V `sfence.vma x0, rs2`, ARMv7 `TLBIASID`).
    pub fn invalidate_asid(&self, asid: u16) {
        match self {
            Self::Aarch64(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.tlbi_asid(asid);
                }
            }
            Self::Riscv(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.sfence_vma(None, Some(asid));
                }
            }
            Self::Armv7(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.tlbi_asid(asid as u8);
                }
            }
            Self::Armv7Lpae(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.tlbi_asid(asid as u8);
                }
            }
            Self::X86(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
        }
    }

    /// Flush all cached entries inside the architectural MMU TLB.
    pub fn invalidate_all(&self) {
        match self {
            Self::X86(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
            Self::Aarch64(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
            Self::Riscv(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
            Self::Armv7(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
            Self::Armv7Lpae(t) => {
                if let Ok(mut g) = t.inner.lock() {
                    g.invalidate_all();
                }
            }
        }
    }

    /// Compact digest of root/ASID/enable/permission paging registers used to detect TLB invalidation.
    #[must_use]
    pub fn paging_token(&self) -> u64 {
        self.paging_status().token
    }

    /// Compact digest of root/ASID/enable paging registers that can change executable instruction
    /// mappings (excluding data-permission-only bits such as RISC-V `sstatus.SUM`/`MXR` so flipping
    /// those flushes TLBs without throwing away the compiled JIT code cache).
    #[must_use]
    pub fn code_paging_token(&self) -> u64 {
        self.paging_status().code_token
    }

    /// Serialize translator state with an architecture tag for `ChipSnapshot`.
    pub fn snapshot(&self) -> Result<(u8, Vec<u8>), String> {
        match self {
            Self::X86(t) => t
                .inner
                .lock()
                .map_err(|_| "X86Paging mutex poisoned".to_string())?
                .snapshot()
                .map(|b| (SNAP_TAG_X86, b)),
            Self::Aarch64(t) => t
                .inner
                .lock()
                .map_err(|_| "Aarch64Vmsa mutex poisoned".to_string())?
                .snapshot()
                .map(|b| (SNAP_TAG_AARCH64, b)),
            Self::Riscv(t) => t
                .inner
                .lock()
                .map_err(|_| "RiscvSv mutex poisoned".to_string())?
                .snapshot()
                .map(|b| (SNAP_TAG_RISCV, b)),
            Self::Armv7(t) => t
                .inner
                .lock()
                .map_err(|_| "Armv7Mmu mutex poisoned".to_string())?
                .snapshot()
                .map(|b| (SNAP_TAG_ARMV7, b)),
            Self::Armv7Lpae(t) => t
                .inner
                .lock()
                .map_err(|_| "Armv7LpaeMmu mutex poisoned".to_string())?
                .snapshot()
                .map(|b| (SNAP_TAG_ARMV7_LPAE, b)),
        }
    }

    /// Restore translator state from a tagged snapshot produced by [`Self::snapshot`].
    pub fn restore(&self, tag: u8, data: &[u8]) -> Result<(), String> {
        match (self, tag) {
            (Self::X86(t), SNAP_TAG_X86) => t
                .inner
                .lock()
                .map_err(|_| "X86Paging mutex poisoned".to_string())?
                .restore(data),
            (Self::Aarch64(t), SNAP_TAG_AARCH64) => {
                t.inner
                    .lock()
                    .map_err(|_| "Aarch64Vmsa mutex poisoned".to_string())?
                    .restore(data)?;
                t.ctx.clear_last_a64_fault();
                Ok(())
            }
            (Self::Riscv(t), SNAP_TAG_RISCV) => t
                .inner
                .lock()
                .map_err(|_| "RiscvSv mutex poisoned".to_string())?
                .restore(data),
            (Self::Armv7(t), SNAP_TAG_ARMV7) => t
                .inner
                .lock()
                .map_err(|_| "Armv7Mmu mutex poisoned".to_string())?
                .restore(data),
            (Self::Armv7Lpae(t), SNAP_TAG_ARMV7_LPAE) => t
                .inner
                .lock()
                .map_err(|_| "Armv7LpaeMmu mutex poisoned".to_string())?
                .restore(data),
            _ => Err(format!(
                "translator snapshot architecture tag mismatch ({tag})"
            )),
        }
    }
}
