//! Clean-room ARMv8-M Security Attribution Unit (SAU), IDAU hook, `SG` gate, and MPU.
//!
//! Enforces the ARMv8-M highest-security-wins rule:
//! `NonSecure < NonSecureCallable < Secure`. Overlapping enabled SAU regions resolve to
//! `Secure`; `IDAU` attribution combines via `max()` so `NSC` can never downgrade `Secure`.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};

use crate::mmu::{TranslationFault, TranslationFaultKind};
use crate::trust::{AccessKind, SecurityState};

/// `SAU_CTRL.ENABLE` (bit 0).
pub const SAU_CTRL_ENABLE: u32 = 1 << 0;
/// `SAU_CTRL.ALLNS` (bit 1): when `ENABLE=0`, treat all memory as Non-Secure.
pub const SAU_CTRL_ALLNS: u32 = 1 << 1;

/// `SAU_RLAR.ENABLE` (bit 0).
pub const SAU_RLAR_ENABLE: u32 = 1 << 0;
/// `SAU_RLAR.NSC` (bit 1): Non-Secure Callable region.
pub const SAU_RLAR_NSC: u32 = 1 << 1;

/// `MPU_CTRL.ENABLE` (bit 0).
pub const MPU_CTRL_ENABLE: u32 = 1 << 0;
/// `MPU_CTRL.PRIVDEFENA` (bit 2): enable default background region for privileged accesses.
pub const MPU_CTRL_PRIVDEFENA: u32 = 1 << 2;

/// Security attribution classification (ordered strictly from lowest to highest security).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SauSecurity {
    /// Non-Secure memory.
    NonSecure = 0,
    /// Non-Secure Callable (entry via `SG` instruction only).
    NonSecureCallable = 1,
    /// Secure memory (highest security).
    #[default]
    Secure = 2,
}

/// Output returned by an implementation-defined attribution unit ([`Idau`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IdauResult {
    /// `true` if the address is exempt from security checks (e.g. PPB/system control).
    pub exempt: bool,
    /// `true` if `security` is valid and participates in `max(SAU, IDAU)`.
    pub valid: bool,
    /// Attribution reported by the IDAU.
    pub security: SauSecurity,
    /// Optional IDAU region number.
    pub region: u8,
}

/// Implementation-Defined Attribution Unit (IDAU) hook consulted alongside [`Sau`].
pub trait Idau: Send + Sync {
    /// Query the IDAU attribution for 32-bit address `addr`.
    fn query(&self, addr: u32) -> IdauResult;
}

/// Default no-op IDAU reporting `valid = false, exempt = false`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoIdau;

impl Idau for NoIdau {
    fn query(&self, _addr: u32) -> IdauResult {
        IdauResult::default()
    }
}

/// Single entry in [`TableIdau`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdauRegion {
    /// Inclusive start address.
    pub start: u32,
    /// Inclusive end address.
    pub end: u32,
    /// Security attribution.
    pub security: SauSecurity,
    /// Exempt from security attribution.
    pub exempt: bool,
    /// Region identifier.
    pub region: u8,
}

/// Deterministic table-backed [`Idau`] implementation.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableIdau {
    /// Configured IDAU regions (first matching wins; highest-security-wins on overlap).
    pub regions: Vec<IdauRegion>,
}

impl Idau for TableIdau {
    fn query(&self, addr: u32) -> IdauResult {
        let mut out = IdauResult::default();
        for r in &self.regions {
            if addr >= r.start && addr <= r.end {
                if r.exempt {
                    out.exempt = true;
                }
                if !out.valid || r.security > out.security {
                    out.valid = true;
                    out.security = r.security;
                    out.region = r.region;
                }
            }
        }
        out
    }
}

/// Resolved ARMv8-M security attribution for a single address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SauAttr {
    /// Final combined security level after applying highest-security-wins.
    pub security: SauSecurity,
    /// `true` if IDAU marked the address exempt.
    pub exempt: bool,
    /// `true` if two or more enabled SAU regions overlapped at this address (forcing `Secure`).
    pub overlapped: bool,
    /// Matching SAU region index, if uniquely matched.
    pub sau_region: Option<u8>,
}

/// One SAU region descriptor (`RBAR` + `RLAR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SauRegion {
    /// Base address register (`bits[31:5]`; low 5 bits RES0).
    pub rbar: u32,
    /// Limit address register (`bits[31:5]` limit, bit 1 `NSC`, bit 0 `ENABLE`).
    pub rlar: u32,
}

impl SauRegion {
    /// Build an enabled SAU region covering `[base & !0x1f, limit | 0x1f]`.
    #[must_use]
    pub const fn new(base: u32, limit: u32, nsc: bool, enabled: bool) -> Self {
        let mut rlar = limit & !0x1f;
        if nsc {
            rlar |= SAU_RLAR_NSC;
        }
        if enabled {
            rlar |= SAU_RLAR_ENABLE;
        }
        Self {
            rbar: base & !0x1f,
            rlar,
        }
    }

    /// Inclusive aligned base address.
    #[must_use]
    pub const fn base(self) -> u32 {
        self.rbar & !0x1f
    }

    /// Inclusive aligned limit address.
    #[must_use]
    pub const fn limit(self) -> u32 {
        self.rlar | 0x1f
    }

    /// Return `true` when `RLAR.ENABLE` is set.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        (self.rlar & SAU_RLAR_ENABLE) != 0
    }

    /// Return `true` when `RLAR.NSC` is set.
    #[must_use]
    pub const fn is_nsc(self) -> bool {
        (self.rlar & SAU_RLAR_NSC) != 0
    }

    /// Return `true` if `addr` matches this enabled region.
    #[must_use]
    pub const fn matches(self, addr: u32) -> bool {
        self.is_enabled()
            && self.base() <= self.limit()
            && addr >= self.base()
            && addr <= self.limit()
    }
}

/// ARMv8-M Security Attribution Unit (SAU).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sau {
    /// `SAU_CTRL` register (`ENABLE` bit 0, `ALLNS` bit 1).
    pub ctrl: u32,
    /// `SAU_RNR` currently selected region index.
    pub rnr: u8,
    /// Configured SAU regions (typically 8).
    pub regions: Vec<SauRegion>,
}

impl Default for Sau {
    fn default() -> Self {
        Self::new(8)
    }
}

impl Sau {
    /// Construct an SAU with `num_regions` disabled regions (`CTRL = 0`, all Secure).
    #[must_use]
    pub fn new(num_regions: usize) -> Self {
        Self {
            ctrl: 0,
            rnr: 0,
            regions: vec![SauRegion::default(); num_regions],
        }
    }

    /// Return the configured region count (`SAU_TYPE.SREGION`).
    #[must_use]
    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// Write `SAU_RBAR` for the currently selected `rnr` (ignoring out-of-range indices).
    pub fn write_rbar(&mut self, val: u32) {
        if let Some(r) = self.regions.get_mut(usize::from(self.rnr)) {
            r.rbar = val & !0x1f;
        }
    }

    /// Write `SAU_RLAR` for the currently selected `rnr` (ignoring out-of-range indices).
    pub fn write_rlar(&mut self, val: u32) {
        if let Some(r) = self.regions.get_mut(usize::from(self.rnr)) {
            r.rlar = val & (!0x1f | SAU_RLAR_NSC | SAU_RLAR_ENABLE);
        }
    }

    /// Compute the combined SAU + IDAU attribution for `addr`.
    #[must_use]
    pub fn attribute(&self, addr: u32, idau: &dyn Idau) -> SauAttr {
        let idau_res = idau.query(addr);
        if idau_res.exempt {
            return SauAttr {
                security: SauSecurity::NonSecure,
                exempt: true,
                overlapped: false,
                sau_region: None,
            };
        }
        let enabled = (self.ctrl & SAU_CTRL_ENABLE) != 0;
        let allns = (self.ctrl & SAU_CTRL_ALLNS) != 0;

        let (sau_sec, overlapped, sau_region) = if !enabled {
            if allns {
                (SauSecurity::NonSecure, false, None)
            } else {
                (SauSecurity::Secure, false, None)
            }
        } else {
            let mut matched: Option<usize> = None;
            let mut count = 0usize;
            for (i, r) in self.regions.iter().enumerate() {
                if r.matches(addr) {
                    count += 1;
                    matched = Some(i);
                }
            }
            match (count, matched) {
                (0, _) => (SauSecurity::Secure, false, None),
                (1, Some(i)) => {
                    let sec = if self.regions[i].is_nsc() {
                        SauSecurity::NonSecureCallable
                    } else {
                        SauSecurity::NonSecure
                    };
                    (sec, false, Some(i as u8))
                }
                // Multiple overlapping SAU regions force Secure (SRVALID = 0).
                _ => (SauSecurity::Secure, true, None),
            }
        };

        let security = if idau_res.valid {
            sau_sec.max(idau_res.security)
        } else {
            sau_sec
        };
        SauAttr {
            security,
            exempt: false,
            overlapped,
            sau_region,
        }
    }

    /// Validate a normal (non-`SG`) memory access from `caller` to `addr`.
    pub fn check_access(
        &self,
        addr: u32,
        caller: SecurityState,
        kind: AccessKind,
        idau: &dyn Idau,
    ) -> Result<SauAttr, TranslationFault> {
        let attr = self.attribute(addr, idau);
        if attr.exempt {
            return Ok(attr);
        }
        match caller {
            SecurityState::NonSecure => {
                if attr.security != SauSecurity::NonSecure {
                    return Err(TranslationFault::s1(
                        u64::from(addr),
                        TranslationFaultKind::SecurityViolation,
                        0,
                        format!(
                            "Non-Secure {:?} to {:?} address {addr:#x} blocked (use SG for NSC)",
                            kind, attr.security
                        ),
                    ));
                }
                Ok(attr)
            }
            SecurityState::Secure | SecurityState::Root => {
                if kind == AccessKind::Exec && attr.security == SauSecurity::NonSecure {
                    return Err(TranslationFault::s1(
                        u64::from(addr),
                        TranslationFaultKind::SecurityViolation,
                        0,
                        format!("Secure fetch of Non-Secure address {addr:#x} blocked"),
                    ));
                }
                Ok(attr)
            }
            _ => Err(TranslationFault::s1(
                u64::from(addr),
                TranslationFaultKind::SecurityViolation,
                0,
                format!("unsupported caller security state {caller}"),
            )),
        }
    }

    /// Validate a TrustZone-M `SG` (Secure Gateway) instruction executed at `addr`.
    ///
    /// Transitions `NonSecure -> Secure` only when `addr` resolves to `NonSecureCallable`.
    pub fn check_sg(
        &self,
        addr: u32,
        caller: SecurityState,
        idau: &dyn Idau,
    ) -> Result<SecurityState, TranslationFault> {
        let attr = self.attribute(addr, idau);
        match caller {
            SecurityState::NonSecure => {
                if attr.security == SauSecurity::NonSecureCallable && !attr.exempt {
                    Ok(SecurityState::Secure)
                } else {
                    Err(TranslationFault::s1(
                        u64::from(addr),
                        TranslationFaultKind::SecurityViolation,
                        0,
                        format!(
                            "SG from Non-Secure requires NSC region; got {:?}",
                            attr.security
                        ),
                    ))
                }
            }
            SecurityState::Secure => Ok(SecurityState::Secure),
            other => Err(TranslationFault::s1(
                u64::from(addr),
                TranslationFaultKind::SecurityViolation,
                0,
                format!("SG invalid in security state {other}"),
            )),
        }
    }

    /// Serialize SAU state.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore SAU state.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}

/// One PMSAv8 (ARMv8-M) MPU region (`RBAR` + `RLAR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MpuRegion {
    /// `RBAR`: `BASE[31:5] | SH[4:3] | AP[2:1] | XN[0]`.
    pub rbar: u32,
    /// `RLAR`: `LIMIT[31:5] | AttrIndx[3:1] | EN[0]`.
    pub rlar: u32,
}

impl MpuRegion {
    /// Construct an ARMv8-M MPU region.
    #[must_use]
    pub const fn new(base: u32, limit: u32, ap: u8, xn: bool, enabled: bool) -> Self {
        let rbar = (base & !0x1f) | (((ap as u32) & 0b11) << 1) | if xn { 1 } else { 0 };
        let rlar = (limit & !0x1f) | if enabled { 1 } else { 0 };
        Self { rbar, rlar }
    }

    /// Return `true` if `EN` is set and `addr` lies in `[base, limit | 0x1f]`.
    #[must_use]
    pub const fn matches(self, addr: u32) -> bool {
        let en = (self.rlar & 1) != 0;
        let base = self.rbar & !0x1f;
        let limit = self.rlar | 0x1f;
        en && base <= limit && addr >= base && addr <= limit
    }
}

/// ARMv8-M PMSAv8 Memory Protection Unit (MPU).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Armv8mMpu {
    /// `MPU_CTRL` register (`ENABLE` bit 0, `PRIVDEFENA` bit 2).
    pub ctrl: u32,
    /// Selected region index.
    pub rnr: u8,
    /// Configured MPU regions.
    pub regions: Vec<MpuRegion>,
}

impl Default for Armv8mMpu {
    fn default() -> Self {
        Self::new(8)
    }
}

impl Armv8mMpu {
    /// Construct a disabled MPU with `num_regions` slots.
    #[must_use]
    pub fn new(num_regions: usize) -> Self {
        Self {
            ctrl: 0,
            rnr: 0,
            regions: vec![MpuRegion::default(); num_regions],
        }
    }

    /// Check whether `addr` may be accessed with `kind` and privilege `privileged`.
    pub fn check_access(
        &self,
        addr: u32,
        privileged: bool,
        kind: AccessKind,
    ) -> Result<(), TranslationFault> {
        if (self.ctrl & MPU_CTRL_ENABLE) == 0 {
            return Ok(());
        }
        let mut matched: Option<MpuRegion> = None;
        for &r in &self.regions {
            if r.matches(addr) {
                if matched.is_some() {
                    return Err(TranslationFault::s1(
                        u64::from(addr),
                        TranslationFaultKind::PermissionDenied,
                        0,
                        "overlapping PMSAv8 MPU regions (MemManage fault)",
                    ));
                }
                matched = Some(r);
            }
        }
        let Some(region) = matched else {
            if privileged && (self.ctrl & MPU_CTRL_PRIVDEFENA) != 0 {
                return Ok(());
            }
            return Err(TranslationFault::s1(
                u64::from(addr),
                TranslationFaultKind::PermissionDenied,
                0,
                "address missed all enabled MPU regions",
            ));
        };
        let ap = ((region.rbar >> 1) & 0b11) as u8;
        let xn = (region.rbar & 1) != 0;
        if kind == AccessKind::Exec && xn {
            return Err(TranslationFault::s1(
                u64::from(addr),
                TranslationFaultKind::PermissionDenied,
                0,
                "MPU XN bit blocked execution",
            ));
        }
        let (r_ok, w_ok) = match (ap, privileged) {
            (0b00, true) => (true, true),
            (0b00, false) => (false, false),
            (0b01, _) => (true, true),
            (0b10, true) => (true, false),
            (0b10, false) => (false, false),
            (0b11, _) => (true, false),
            _ => (false, false),
        };
        let ok = match kind {
            AccessKind::Read | AccessKind::DmaRead | AccessKind::Exec => r_ok,
            AccessKind::Write | AccessKind::DmaWrite => w_ok,
        };
        if !ok {
            return Err(TranslationFault::s1(
                u64::from(addr),
                TranslationFaultKind::PermissionDenied,
                0,
                format!("MPU AP={ap:#04b} denied {:?} (priv={privileged})", kind),
            ));
        }
        Ok(())
    }

    /// Serialize MPU state.
    pub fn snapshot(&self) -> Result<Vec<u8>, String> {
        postcard::to_allocvec(self).map_err(|e| e.to_string())
    }

    /// Restore MPU state.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), String> {
        *self = postcard::from_bytes(data).map_err(|e| e.to_string())?;
        Ok(())
    }
}
