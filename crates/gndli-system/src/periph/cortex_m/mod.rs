//! Clean-room ARMv8-M / Cortex-M33 (`thumbv8m.main-none-eabihf` + FPv5-SP-D16) runtime support.
//!
//! Provides:
//! - [`CortexMSysDecoder`]: wraps Ghidra `ARM:LE:32:v8-m` (or `Cortex`) decoders to fix
//!   silent SLEIGH semantic gaps (`SEV` 0-op, inverted `PRIMASK`, broken `MSR PRIMASK` /
//!   `MSR APSR`, unguarded `LDAEX`/`STLEX`, `VCMP` `NaN` carry flag, signed-32 `VCVT.U32.F32`,
//!   wrapping `QADD`/`QSUB`, `USAT`/`SSAT` truncation/off-by-1/missing `ItCond`, wide logical-S
//!   shift carry), track `CONTROL.FPCA`, and emit inline `MSPLIM`/`PSPLIM` stack-limit guards.
//! - [`CortexMScs`] / [`SharedCortexMScs`]: System Control Space (`0xe000_e000`, `4 KiB`)
//!   combining `ICTR`, `ACTLR`, `SysTick`, embedded [`crate::periph::Nvic`], `SCB`, `DEMCR`,
//!   `STIR`, and FP extension (`FPCCR`/`FPCAR`/`FPDSCR`/`MVFR0..2`).
//! - [`CortexMDwt`] / [`SharedCortexMDwt`]: Data Watchpoint and Trace (`0xe000_1000`, `4 KiB`)
//!   exposing `CTRL` and instruction-synced `CYCCNT`.
//! - [`CortexMEventHub`]: cross-core `SEV` event broadcast for ARMv8-M `WFE` wakeup.
//! - [`CortexMExclusiveHub`]: cross-core `LDREX`/`STREX`/`LDAEX`/`STLEX` reservation monitor
//!   backed by [`crate::smp::AtomicExclusiveMonitor`].
//! - [`SharedPeripheral`]: generic `Arc<Mutex<P>>` [`Peripheral`] wrapper enabling multiple cores
//!   to share a single stateful SoC peripheral while distinguishing caller via `BusTxn::initiator`.
//! - [`crate::Chip`] extension methods for reset, core boot, exception entry/stacking,
//!   `EXC_RETURN` unstacking, IRQ delivery, and fault escalation.

#![forbid(unsafe_code)]

use core::any::Any;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gndli_sleigh::{ExecutionFidelity, IsaInfo};

use crate::bus::{BusError, Peripheral};
use crate::smp::{AtomicExclusiveMonitor, ExclusiveToken};
use crate::time::SimTime;
use crate::trust::BusTxn;

mod decode_helpers;
pub mod decoder;
mod runtime;
pub mod scs;
pub(crate) mod sysops;

pub use decoder::CortexMSysDecoder;
pub use scs::{
    CM_DWT_BASE, CM_DWT_SIZE, CM_SCS_BASE, CM_SCS_SIZE, CortexMDwt, CortexMScs, SharedCortexMDwt,
    SharedCortexMScs,
};

/// Base address of ARMv8-M `EXC_RETURN` magic return values (`0xFF00_0000..=0xFFFF_FFFF`).
pub const CM_EXC_RETURN_BASE: u64 = 0xff00_0000;

/// Maximum `EXC_RETURN` address (`0xFFFF_FFFF`).
pub const CM_EXC_RETURN_LAST: u64 = 0xffff_ffff;

/// Reset value of `LR` on ARMv8-M.
pub const CM_RESET_LR: u32 = 0xffff_ffff;

/// Exception number: Non-Maskable Interrupt.
pub const CM_EXC_NMI: u32 = 2;
/// Exception number: HardFault.
pub const CM_EXC_HARDFAULT: u32 = 3;
/// Exception number: MemManage fault.
pub const CM_EXC_MEMMANAGE: u32 = 4;
/// Exception number: BusFault.
pub const CM_EXC_BUSFAULT: u32 = 5;
/// Exception number: UsageFault.
pub const CM_EXC_USAGEFAULT: u32 = 6;
/// Exception number: SVCall.
pub const CM_EXC_SVCALL: u32 = 11;
/// Exception number: PendSV.
pub const CM_EXC_PENDSV: u32 = 14;
/// Exception number: SysTick.
pub const CM_EXC_SYSTICK: u32 = 15;
/// First external NVIC IRQ exception number (`IRQ 0` -> exception `16`).
pub const CM_EXC_EXTERNAL_BASE: u32 = 16;

/// `EXC_RETURN`: Handler mode, MSP, basic 8-word frame (Secure / non-TZ).
pub const CM_EXC_RET_HANDLER_MSP: u32 = 0xffff_fff1;
/// `EXC_RETURN`: Thread mode, MSP, basic 8-word frame (Secure / non-TZ).
pub const CM_EXC_RET_THREAD_MSP: u32 = 0xffff_fff9;
/// `EXC_RETURN`: Thread mode, PSP, basic 8-word frame (Secure / non-TZ).
pub const CM_EXC_RET_THREAD_PSP: u32 = 0xffff_fffd;
/// `EXC_RETURN`: Handler mode, MSP, extended FP frame (Secure / non-TZ).
pub const CM_EXC_RET_HANDLER_MSP_FP: u32 = 0xffff_ffe1;
/// `EXC_RETURN`: Thread mode, MSP, extended FP frame (Secure / non-TZ).
pub const CM_EXC_RET_THREAD_MSP_FP: u32 = 0xffff_ffe9;
/// `EXC_RETURN`: Thread mode, PSP, extended FP frame (Secure / non-TZ).
pub const CM_EXC_RET_THREAD_PSP_FP: u32 = 0xffff_ffed;

/// `CONTROL` bit 0: `nPRIV` (`1` = unprivileged Thread mode).
pub const CM_CONTROL_NPRIV: u32 = 1 << 0;
/// `CONTROL` bit 1: `SPSEL` (`1` = use `PSP` in Thread mode).
pub const CM_CONTROL_SPSEL: u32 = 1 << 1;
/// `CONTROL` bit 2: `FPCA` (`1` = floating-point context active).
pub const CM_CONTROL_FPCA: u32 = 1 << 2;

/// `CFSR` bit 8: `IACCVIOL` (instruction access violation, MMFSR).
pub const CM_CFSR_IACCVIOL: u32 = 1 << 0;
/// `CFSR` bit 1: `DACCVIOL` (data access violation, MMFSR).
pub const CM_CFSR_DACCVIOL: u32 = 1 << 1;
/// `CFSR` bit 8: `IBUSERR` (instruction bus error, BFSR).
pub const CM_CFSR_IBUSERR: u32 = 1 << 8;
/// `CFSR` bit 9: `PRECISERR` (precise data bus error, BFSR).
pub const CM_CFSR_PRECISERR: u32 = 1 << 9;
/// `CFSR` bit 15: `BFARVALID` (BFAR holds valid fault address).
pub const CM_CFSR_BFARVALID: u32 = 1 << 15;
/// `CFSR` bit 16: `UNDEFINSTR` (undefined instruction, UFSR).
pub const CM_CFSR_UNDEFINSTR: u32 = 1 << 16;
/// `CFSR` bit 17: `INVSTATE` (invalid EPSR.T or IT state, UFSR).
pub const CM_CFSR_INVSTATE: u32 = 1 << 17;
/// `CFSR` bit 20: `STKOF` (ARMv8-M stack overflow past `MSPLIM`/`PSPLIM`, UFSR).
pub const CM_CFSR_STKOF: u32 = 1 << 20;

/// `HFSR` bit 30: `FORCED` (configurable fault escalated to HardFault).
pub const CM_HFSR_FORCED: u32 = 1 << 30;

// `extra_sysregs` keys for snapshot-transparent Cortex-M33 state (`0xffff_c300..`).
pub(crate) const CM_KEY_MSP: u32 = 0xffff_c300;
pub(crate) const CM_KEY_PSP: u32 = 0xffff_c301;
pub(crate) const CM_KEY_MSPLIM: u32 = 0xffff_c302;
pub(crate) const CM_KEY_PSPLIM: u32 = 0xffff_c303;
pub(crate) const CM_KEY_PRIMASK: u32 = 0xffff_c304;
pub(crate) const CM_KEY_BASEPRI: u32 = 0xffff_c305;
pub(crate) const CM_KEY_FAULTMASK: u32 = 0xffff_c306;
pub(crate) const CM_KEY_CONTROL: u32 = 0xffff_c307;
pub(crate) const CM_KEY_IPSR: u32 = 0xffff_c308;
pub(crate) const CM_KEY_EVENT_REG: u32 = 0xffff_c309;
pub(crate) const CM_KEY_WAIT_MODE: u32 = 0xffff_c30a;
pub(crate) const CM_KEY_SEEN_SEV_EPOCH: u32 = 0xffff_c30b;
pub(crate) const CM_KEY_SEEN_SEVONPEND: u32 = 0xffff_c30c;
pub(crate) const CM_KEY_FP_INEXACT: u32 = 0xffff_c30d;
pub(crate) const CM_KEY_FP_ENABLED: u32 = 0xffff_c30e;
pub(crate) const CM_KEY_ACTIVE_DEPTH: u32 = 0xffff_c310;
pub(crate) const CM_KEY_ACTIVE_BASE: u32 = 0xffff_c320;
pub(crate) const CM_MAX_ACTIVE_DEPTH: usize = 32;

pub(crate) const CM_WAIT_NONE: u64 = 0;
pub(crate) const CM_WAIT_WFI: u64 = 1;
pub(crate) const CM_WAIT_WFE: u64 = 2;

const SHADOW_REG_MIN_OFFSET: u64 = 0x3f00;
const SHADOW_REG_ALIGN: u64 = 16;

/// Offsets inside SLEIGH `register` space for zero-overhead inline Cortex-M shadow flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CortexMShadowRegs {
    /// 1-byte `CONTROL.FPCA` flag (`0` = inactive, `1` = active).
    pub(crate) fpca_offset: u64,
    /// 4-byte active stack pointer limit (`MSPLIM` or `PSPLIM`; `0` = disabled).
    pub(crate) splim_offset: u64,
}

/// Compute deterministic unused offsets inside `isa`'s `register` space for inline shadow flags.
#[must_use]
pub(crate) fn cm_shadow_regs(isa: &IsaInfo) -> CortexMShadowRegs {
    let max_end = isa
        .registers
        .all()
        .iter()
        .map(gndli_sleigh::RegisterDef::end_offset)
        .max()
        .unwrap_or(0);
    let base = max_end
        .next_multiple_of(SHADOW_REG_ALIGN)
        .max(SHADOW_REG_MIN_OFFSET);
    CortexMShadowRegs {
        fpca_offset: base,
        splim_offset: base + 4,
    }
}

/// Shared cross-core `SEV` event broadcast hub for multi-core ARMv8-M `WFE` wakeup.
#[derive(Debug, Default)]
pub struct CortexMEventHub {
    sev_epoch: AtomicU64,
}

impl CortexMEventHub {
    /// Create a fresh event hub with epoch `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sev_epoch: AtomicU64::new(0),
        }
    }

    /// Broadcast `SEV` to all attached cores, returning the incremented epoch.
    pub fn send_event(&self) -> u64 {
        self.sev_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Return the current monotonic `SEV` broadcast epoch.
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.sev_epoch.load(Ordering::Acquire)
    }
}

/// Per-core active exclusive reservation entry recorded by [`CortexMExclusiveHub`].
#[derive(Clone, Copy, Debug)]
struct CoreExclusiveSlot {
    token: ExclusiveToken,
    addr: u64,
    width: u8,
    expected_val: u32,
}

/// Cross-core `LDREX`/`STREX`/`LDAEX`/`STLEX` reservation coordinator backed by
/// [`AtomicExclusiveMonitor`] plus per-core reservation metadata.
#[derive(Debug, Default)]
pub struct CortexMExclusiveHub {
    monitor: AtomicExclusiveMonitor,
    slots: Mutex<BTreeMap<u16, CoreExclusiveSlot>>,
}

impl CortexMExclusiveHub {
    /// Create a fresh exclusive monitor hub.
    #[must_use]
    pub fn new() -> Self {
        Self {
            monitor: AtomicExclusiveMonitor::default(),
            slots: Mutex::new(BTreeMap::new()),
        }
    }

    /// Record an exclusive load reservation for `core_id` at `(addr, width)` with observed bytes.
    pub fn reserve(&self, core_id: u16, addr: u64, width: u8, observed_val: u32) -> bool {
        let clamped_w = match width {
            1 | 2 | 4 => width,
            _ => 4,
        };
        let Ok(token) = self.monitor.reserve(core_id, addr, clamped_w) else {
            return false;
        };
        if let Ok(mut guard) = self.slots.lock() {
            let _prev = guard.insert(
                core_id,
                CoreExclusiveSlot {
                    token,
                    addr,
                    width: clamped_w,
                    expected_val: observed_val,
                },
            );
            true
        } else {
            false
        }
    }

    /// Check and consume `core_id`'s reservation for `(addr, width)` against `current_val`.
    pub fn check_and_consume(&self, core_id: u16, addr: u64, width: u8, current_val: u32) -> bool {
        let slot = match self.slots.lock() {
            Ok(mut guard) => guard.remove(&core_id),
            Err(_poisoned) => return false,
        };
        let Some(entry) = slot else {
            return false;
        };
        if entry.addr != addr || entry.width != width || entry.expected_val != current_val {
            return false;
        }
        matches!(self.monitor.store_exclusive(entry.token), Ok(true))
    }

    /// Clear `core_id`'s local reservation (`CLREX` or exception entry/exit).
    pub fn clear_core(&self, core_id: u16) {
        if let Ok(mut guard) = self.slots.lock() {
            let _removed = guard.remove(&core_id);
        }
    }

    /// Invalidate any core's active reservation overlapping `addr`'s granule (e.g. `STL*`/DMA).
    pub fn invalidate_addr(&self, addr: u64) {
        self.monitor.invalidate_addr(addr);
        let granule = self.monitor.granule();
        let mask = !(granule - 1);
        let target = addr & mask;
        if let Ok(mut guard) = self.slots.lock() {
            guard.retain(|_, slot| (slot.addr & mask) != target);
        }
    }

    /// Clear all reservations across all cores.
    pub fn clear_all(&self) {
        self.monitor.clear_all();
        if let Ok(mut guard) = self.slots.lock() {
            guard.clear();
        }
    }
}

/// Configuration passed to [`crate::Chip::enable_cortex_m`].
#[derive(Clone, Debug)]
pub struct CortexMConfig {
    /// Initial Vector Table Offset Register (`SCB.VTOR`, 128-byte aligned).
    pub vtor: u32,
    /// Optional pre-created [`SharedCortexMScs`]; a fresh instance is created when `None`.
    pub scs: Option<SharedCortexMScs>,
    /// Optional pre-created [`SharedCortexMDwt`]; a fresh instance is created when `None`.
    pub dwt: Option<SharedCortexMDwt>,
    /// Mount `scs` at [`CM_SCS_BASE`] (`0xe000_e000`) automatically when `true`.
    pub map_scs: bool,
    /// Mount `dwt` at [`CM_DWT_BASE`] (`0xe000_1000`) automatically when `true`.
    pub map_dwt: bool,
    /// Enable FPv5-SP-D16 extended exception stacking (`CONTROL.FPCA` tracking).
    pub fp_enabled: bool,
    /// When `true`, unmapped/permission memory faults, `UDF`, and `STKOF` return host
    /// `SysExit::BusFault` / `SysExit::HostTrap` instead of entering `BusFault`/`HardFault`.
    pub trap_faults_to_host: bool,
    /// Optional shared cross-core [`CortexMEventHub`] for `SEV`/`WFE` wakeup.
    pub event_hub: Option<Arc<CortexMEventHub>>,
    /// Optional shared cross-core [`CortexMExclusiveHub`] for `LDREX`/`STREX`/`LDAEX`/`STLEX`.
    pub exclusive_hub: Option<Arc<CortexMExclusiveHub>>,
    /// Number of implemented NVIC/SHPR priority bits (`1..=8`, e.g. `4` on RP2350 -> `0xf0`).
    pub prio_bits: u8,
    /// When `true`, enforce ARMv8-M TrustZone `NVIC.ITNS` security filtering on `CortexMScs`.
    pub trustzone_enabled: bool,
}

impl Default for CortexMConfig {
    fn default() -> Self {
        Self {
            vtor: 0,
            scs: None,
            dwt: None,
            map_scs: true,
            map_dwt: true,
            fp_enabled: true,
            trap_faults_to_host: false,
            event_hub: None,
            exclusive_hub: None,
            prio_bits: 4,
            trustzone_enabled: false,
        }
    }
}

/// Internal runtime handles attached to a [`crate::Chip`] configured in Cortex-M33 mode.
#[derive(Clone, Debug)]
pub(crate) struct CortexMRuntime {
    pub(crate) core_id: u16,
    pub(crate) scs: SharedCortexMScs,
    pub(crate) dwt: Option<SharedCortexMDwt>,
    pub(crate) event_hub: Option<Arc<CortexMEventHub>>,
    pub(crate) exclusive_hub: Option<Arc<CortexMExclusiveHub>>,
    pub(crate) shadow: CortexMShadowRegs,
    pub(crate) fp_enabled: bool,
    pub(crate) trap_faults_to_host: bool,
}

/// Generic thread-safe [`Peripheral`] adapter allowing multiple [`crate::Chip`] instances to
/// mount and share one stateful SoC peripheral (distinguishing callers via `txn.initiator`).
///
/// When `primary_owner` is `true`, [`Peripheral::tick`], [`Peripheral::reset`],
/// [`Peripheral::snapshot`], and [`Peripheral::restore`] forward to the inner device; secondary
/// shares act as non-owning MMIO aliases so multi-core `Machine` ticks/snapshots do not double-tick
/// or corrupt shared state.
#[derive(Debug)]
pub struct SharedPeripheral<P: Peripheral> {
    inner: Arc<Mutex<P>>,
    name: String,
    size: u64,
    fidelity: ExecutionFidelity,
    primary_owner: bool,
}

impl<P: Peripheral> SharedPeripheral<P> {
    /// Wrap `device` as the primary owning [`SharedPeripheral`].
    #[must_use]
    pub fn new(device: P) -> Self {
        let name = device.name().to_string();
        let size = device.size();
        let fidelity = device.fidelity();
        Self {
            inner: Arc::new(Mutex::new(device)),
            name,
            size,
            fidelity,
            primary_owner: true,
        }
    }

    /// Create a non-owning secondary alias handle targeting the same inner peripheral.
    #[must_use]
    pub fn share(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            name: self.name.clone(),
            size: self.size,
            fidelity: self.fidelity,
            primary_owner: false,
        }
    }

    /// Return `true` if this handle is the primary owner (ticks/snapshots/resets forward).
    #[must_use]
    pub const fn is_primary(&self) -> bool {
        self.primary_owner
    }

    /// Borrow the underlying shared `Arc<Mutex<P>>` for direct host inspection or wiring.
    #[must_use]
    pub const fn inner(&self) -> &Arc<Mutex<P>> {
        &self.inner
    }

    fn lock_inner(&self) -> Result<std::sync::MutexGuard<'_, P>, BusError> {
        self.inner.lock().map_err(|_| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "shared peripheral mutex poisoned".to_string(),
        })
    }
}

impl<P: Peripheral> Peripheral for SharedPeripheral<P> {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        self.fidelity
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.lock_inner()?.read(offset, txn, buf)
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.lock_inner()?.write(offset, txn, data)
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        if self.primary_owner {
            self.lock_inner()?.tick(now)
        } else {
            Ok(())
        }
    }

    fn pending_irq(&self) -> Option<u32> {
        if self.primary_owner {
            match self.inner.lock() {
                Ok(guard) => guard.pending_irq(),
                Err(_poisoned) => None,
            }
        } else {
            None
        }
    }

    fn pending_irqs(&self) -> Vec<u32> {
        if self.primary_owner {
            match self.inner.lock() {
                Ok(guard) => guard.pending_irqs(),
                Err(_poisoned) => Vec::new(),
            }
        } else {
            Vec::new()
        }
    }

    fn reset(&mut self) -> Result<(), BusError> {
        if self.primary_owner {
            self.lock_inner()?.reset()
        } else {
            Ok(())
        }
    }

    fn ttd_supported(&self) -> bool {
        match self.inner.lock() {
            Ok(guard) => guard.ttd_supported(),
            Err(_poisoned) => false,
        }
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        if self.primary_owner {
            self.lock_inner()?.snapshot()
        } else {
            Ok(Vec::new())
        }
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if self.primary_owner {
            self.lock_inner()?.restore(data)
        } else {
            Ok(())
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod sat_tests {
    use super::sysops::{SatOutcome, eval_usat_ssat};

    struct SatCase {
        raw: u32,
        hw1: u16,
        hw2: u16,
        is_unsigned: bool,
        expected: SatOutcome,
    }

    #[test]
    fn eval_ssat16_and_usat16_dual_halfword_lanes() {
        let cases = [
            SatCase {
                raw: 0x0100_0005,
                hw1: 0xf320,
                hw2: 0x0107,
                is_unsigned: false,
                expected: SatOutcome {
                    value: 0x007f_0005,
                    saturated: true,
                },
            },
            SatCase {
                raw: 0xfffe_0005,
                hw1: 0xf3a0,
                hw2: 0x0207,
                is_unsigned: true,
                expected: SatOutcome {
                    value: 0x0000_0005,
                    saturated: true,
                },
            },
            SatCase {
                raw: 0x0100_ff00,
                hw1: 0xf320,
                hw2: 0x0107,
                is_unsigned: false,
                expected: SatOutcome {
                    value: 0x007f_ff80,
                    saturated: true,
                },
            },
            SatCase {
                raw: 0x8000_7fff,
                hw1: 0xf320,
                hw2: 0x010f,
                is_unsigned: false,
                expected: SatOutcome {
                    value: 0x8000_7fff,
                    saturated: false,
                },
            },
            SatCase {
                raw: 0x8000_7fff,
                hw1: 0xf3a0,
                hw2: 0x010f,
                is_unsigned: true,
                expected: SatOutcome {
                    value: 0x0000_7fff,
                    saturated: true,
                },
            },
            SatCase {
                raw: 0x0000_0ff0,
                hw1: 0xf320,
                hw2: 0x1107,
                is_unsigned: false,
                expected: SatOutcome {
                    value: 0x0000_007f,
                    saturated: true,
                },
            },
        ];
        for c in cases {
            assert_eq!(
                eval_usat_ssat(c.raw, c.hw1, c.hw2, c.is_unsigned),
                c.expected
            );
        }
    }
}
