//! RISC-V M-mode trap delivery, `mret`, NMI injection, and custom watched-CSR handlers.
//!
//! Designed for both bare-metal `RV32` and `RV64` cores regardless of `auto_sync_paging`.

use std::collections::BTreeSet;

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_emu::{EmuExit, MemFaultKind, PagePerm};

use crate::chip::Chip;
use crate::error::{SysError, SysExit};

const CSR_COUNT: u64 = 4096;
const CSR_PAGE_BYTES: u64 = 0x1000;
const CSR_SSTATUS: u16 = 0x100;
const CSR_SEPC: u16 = 0x141;
const CSR_SATP: u16 = 0x180;
const CSR_MSTATUS: u64 = 0x300;
const CSR_MTVEC: u64 = 0x305;
const CSR_MEPC: u16 = 0x341;
const CSR_MCAUSE: u64 = 0x342;
const CSR_MTVAL: u64 = 0x343;

const MSTATUS_MIE_BIT: u32 = 3;
const MSTATUS_MPIE_BIT: u32 = 7;
const MSTATUS_MPP_SHIFT: u32 = 11;
const MSTATUS_MPP_MASK: u64 = 3;

const INSN_SRET: u32 = 0x1020_0073;
const INSN_MRET: u32 = 0x3020_0073;

const MCAUSE_INSN_ACCESS_FAULT: u64 = 1;
const MCAUSE_LOAD_ACCESS_FAULT: u64 = 5;
const MCAUSE_STORE_ACCESS_FAULT: u64 = 7;

/// Handler for custom or watched RISC-V Control and Status Registers (CSRs).
///
/// Installed via [`Chip::set_riscv_csr_handler`], backed by `SoftMmu` watchpoints on the
/// `csreg` address space so it operates even when `auto_sync_paging` is `false`.
pub trait RiscvCsrHandler: Send + Sync {
    /// Handle a guest read of `csr` at instruction `pc`.
    ///
    /// Return `Some(val)` to supply the read value to the guest, or `None` to fall back to
    /// the backing `csreg` slot.
    fn read_csr(&mut self, csr: u16, pc: u64) -> Option<u64>;

    /// Handle a guest write of `val` to `csr` at instruction `pc`.
    ///
    /// Return `true` if handled, or `false` to leave the write in the backing `csreg` slot.
    fn write_csr(&mut self, csr: u16, val: u64, pc: u64) -> bool;

    /// Serialize handler-internal state for deterministic snapshots.
    fn snapshot(&self) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }

    /// Restore handler-internal state from bytes produced by [`Self::snapshot`].
    fn restore(&mut self, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct RiscvMmodeState {
    pub(crate) mmode_traps: bool,
    pub(crate) csr_handler: Option<Box<dyn RiscvCsrHandler>>,
    pub(crate) watched_csrs: BTreeSet<u16>,
}

fn is_riscv(arch: ArchId) -> bool {
    matches!(arch, ArchId::Riscv32 | ArchId::Riscv64)
}

impl Chip {
    /// Install a [`RiscvCsrHandler`] and arm `SoftMmu` read/write watchpoints for `watched_csrs`
    /// in the `csreg` address space (mapping `csreg` automatically if not yet mapped).
    pub fn set_riscv_csr_handler(
        &mut self,
        handler: Box<dyn RiscvCsrHandler>,
        watched_csrs: &[u16],
    ) {
        let prev: Vec<u16> = self.riscv_mmode.watched_csrs.iter().copied().collect();
        self.riscv_mmode.csr_handler = Some(handler);
        self.riscv_mmode.watched_csrs = watched_csrs
            .iter()
            .copied()
            .filter(|&c| u64::from(c) < CSR_COUNT)
            .collect();
        if let Some((sp, width)) = self.ensure_riscv_csr_space_mapped() {
            let stride = u64::from(width);
            for csr in prev {
                self.rearm_csr_watchpoint(sp, stride, csr);
            }
            let active: Vec<u16> = self.riscv_mmode.watched_csrs.iter().copied().collect();
            for csr in active {
                self.rearm_csr_watchpoint(sp, stride, csr);
            }
            self.emu.mmu_mut().flush_all_tlbs();
        }
    }

    /// Enable or disable RISC-V M-mode synchronous fault trap delivery to `mtvec` (`0x305`) and
    /// architectural `mret` interception (mapping `csreg` automatically when enabled).
    pub fn set_riscv_mmode_traps(&mut self, enabled: bool) {
        self.riscv_mmode.mmode_traps = enabled;
        let resolved = if enabled {
            self.ensure_riscv_csr_space_mapped()
        } else {
            self.riscv_csr_space_and_width()
        };
        if let Some((sp, width)) = resolved {
            self.rearm_csr_watchpoint(sp, u64::from(width), CSR_MEPC);
            self.emu.mmu_mut().flush_all_tlbs();
        }
    }

    /// Return whether automatic RISC-V M-mode trap delivery is currently enabled.
    #[must_use]
    pub const fn riscv_mmode_traps(&self) -> bool {
        self.riscv_mmode.mmode_traps
    }

    /// Deliver a RISC-V M-mode trap `(mcause, mtval)` to `mtvec & !3`.
    ///
    /// Updates `mstatus` (`MPIE`, `MIE`, `MPP`), `mepc` (`0x341`), `mcause` (`0x342`), and
    /// `mtval` (`0x343`), elevates privilege to M-mode (`3`), wakes `WFI`, and branches to
    /// `mtvec & !3`. Returns `false` if the chip is not RISC-V, `csreg` is absent,
    /// `mtvec & !3 == 0`, or `mtvec & !3 == pc`.
    pub fn deliver_riscv_mmode_trap(&mut self, mcause: u64, mtval: u64) -> bool {
        if !is_riscv(self.emu.isa_info().arch) {
            return false;
        }
        let Some((sp, width)) = self.riscv_csr_space_and_width() else {
            return false;
        };
        let target = self.read_csr_raw(sp, CSR_MTVEC) & !3;
        if target == 0 {
            return false;
        }
        let pc = self.emu.pc().offset;
        if target == pc {
            return false;
        }
        let mut mstatus = self.read_csr_raw(sp, CSR_MSTATUS);
        let old_mie = (mstatus >> MSTATUS_MIE_BIT) & 1;
        let old_mpp = u64::from(self.priv_level()) & MSTATUS_MPP_MASK;
        mstatus &= !((1u64 << MSTATUS_MIE_BIT)
            | (1u64 << MSTATUS_MPIE_BIT)
            | (MSTATUS_MPP_MASK << MSTATUS_MPP_SHIFT));
        mstatus |= (old_mie << MSTATUS_MPIE_BIT) | (old_mpp << MSTATUS_MPP_SHIFT);
        self.write_csr_raw(sp, CSR_MSTATUS, mstatus);
        self.write_csr_raw(sp, u64::from(CSR_MEPC), pc);
        self.write_csr_raw(sp, CSR_MCAUSE, mcause);
        self.write_csr_raw(sp, CSR_MTVAL, mtval);
        self.priv_level_override = Some(3);
        self.waiting_for_irq = false;
        self.sync_mmu_mode();
        let dspace = self.default_space();
        self.emu.set_pc(Address::new(dspace, target));
        let irq_bit = if width == 4 { 1u64 << 31 } else { 1u64 << 63 };
        if (mcause & irq_bit) != 0 {
            self.irq_count = self.irq_count.saturating_add(1);
        }
        true
    }

    /// Inject a non-maskable RISC-V M-mode interrupt `(mcause, mtval)` directly to `mtvec`.
    pub fn inject_riscv_nmi(&mut self, mcause: u64, mtval: u64) -> bool {
        self.deliver_riscv_mmode_trap(mcause, mtval)
    }

    pub(crate) fn try_riscv_mret(&mut self) -> bool {
        if !self.riscv_mmode.mmode_traps
            || !is_riscv(self.emu.isa_info().arch)
            || self.priv_level() == 0
        {
            return false;
        }
        let Some(sp) = self.riscv_csr_space() else {
            return false;
        };
        let mepc = self.read_csr_raw(sp, u64::from(CSR_MEPC));
        let mut mstatus = self.read_csr_raw(sp, CSR_MSTATUS);
        let mpp = ((mstatus >> MSTATUS_MPP_SHIFT) & MSTATUS_MPP_MASK) as u8;
        let mpie = (mstatus >> MSTATUS_MPIE_BIT) & 1;
        mstatus &= !((1u64 << MSTATUS_MIE_BIT) | (MSTATUS_MPP_MASK << MSTATUS_MPP_SHIFT));
        mstatus |= (mpie << MSTATUS_MIE_BIT) | (1u64 << MSTATUS_MPIE_BIT);
        self.write_csr_raw(sp, CSR_MSTATUS, mstatus);
        self.priv_level_override = Some(mpp);
        self.sync_mmu_mode();
        let dspace = self.default_space();
        self.emu.set_pc(Address::new(dspace, mepc));
        true
    }

    pub(crate) fn try_deliver_riscv_mmode_mem_fault(
        &mut self,
        fault_addr: Address,
        kind: MemFaultKind,
    ) -> bool {
        if !self.riscv_mmode.mmode_traps
            || !is_riscv(self.emu.isa_info().arch)
            || fault_addr.space != self.default_space()
        {
            return false;
        }
        if !matches!(
            kind,
            MemFaultKind::Unmapped
                | MemFaultKind::NoRead
                | MemFaultKind::NoWrite
                | MemFaultKind::NoExec
                | MemFaultKind::PermissionDenied
                | MemFaultKind::WxViolation
        ) {
            return false;
        }
        let pc = self.emu.pc().offset;
        let is_fetch = matches!(kind, MemFaultKind::NoExec) || fault_addr.offset == pc;
        let is_store = !is_fetch
            && (matches!(kind, MemFaultKind::NoWrite | MemFaultKind::WxViolation)
                || (matches!(
                    kind,
                    MemFaultKind::PermissionDenied | MemFaultKind::Unmapped
                ) && self
                    .inspect_faulting_mem_insn(
                        Address::new(self.default_space(), pc),
                        self.default_space(),
                        fault_addr.offset,
                    )
                    .is_some_and(|(w, _, _)| w)));
        let mcause = if is_fetch {
            MCAUSE_INSN_ACCESS_FAULT
        } else if is_store {
            MCAUSE_STORE_ACCESS_FAULT
        } else {
            MCAUSE_LOAD_ACCESS_FAULT
        };
        self.deliver_riscv_mmode_trap(mcause, fault_addr.offset)
    }

    pub(crate) fn try_deliver_riscv_mmode_sys_exit(
        &mut self,
        exit: &SysExit,
        is_write: bool,
        remaining: &mut u64,
        irq_state_dirty: &mut bool,
    ) -> bool {
        if !self.riscv_mmode.mmode_traps {
            return false;
        }
        let delivered = match exit {
            SysExit::TrustViolation { addr, .. } => {
                let mcause = if is_write {
                    MCAUSE_STORE_ACCESS_FAULT
                } else {
                    MCAUSE_LOAD_ACCESS_FAULT
                };
                self.deliver_riscv_mmode_trap(mcause, *addr)
            }
            SysExit::BusFault { addr, reason, .. } => {
                let store =
                    is_write || reason.contains("read-only") || reason.contains("MMIO write");
                let mcause = if store {
                    MCAUSE_STORE_ACCESS_FAULT
                } else {
                    MCAUSE_LOAD_ACCESS_FAULT
                };
                self.deliver_riscv_mmode_trap(mcause, *addr)
            }
            _ => false,
        };
        if delivered {
            *remaining = remaining.saturating_sub(1);
            self.cycles = self.cycles.saturating_add(1);
            *irq_state_dirty = true;
        }
        delivered
    }

    pub(crate) fn ensure_riscv_csr_space_mapped(&mut self) -> Option<(AddressSpaceId, u32)> {
        let (sp, width) = self.riscv_csr_space_and_width()?;
        let total = CSR_COUNT * u64::from(width);
        let mut probe = [0u8; 1];
        let start_ok = self
            .emu
            .mmu()
            .read_phys_raw(Address::new(sp, 0), &mut probe)
            .is_ok();
        let end_ok = self
            .emu
            .mmu()
            .read_phys_raw(Address::new(sp, total - 1), &mut probe)
            .is_ok();
        if !start_ok || !end_ok {
            let mut off = 0u64;
            while off < total {
                let page_len = (total - off).min(CSR_PAGE_BYTES);
                if self
                    .emu
                    .mmu()
                    .read_phys_raw(Address::new(sp, off), &mut probe)
                    .is_err()
                {
                    let _mapped = self.emu.mmu_mut().map_range(
                        Address::new(sp, off),
                        page_len,
                        PagePerm::RW | PagePerm::INIT,
                    );
                }
                off += page_len;
            }
        }
        Some((sp, width))
    }

    pub(crate) fn rearm_csr_watchpoint(&mut self, sp: AddressSpaceId, stride: u64, csr: u16) {
        let watched =
            self.riscv_mmode.csr_handler.is_some() && self.riscv_mmode.watched_csrs.contains(&csr);
        let read = watched
            || (self.auto_sync_paging && csr == CSR_SEPC)
            || (self.riscv_mmode.mmode_traps && csr == CSR_MEPC);
        let write = watched || (self.auto_sync_paging && (csr == CSR_SSTATUS || csr == CSR_SATP));
        let wp_addr = Address::new(sp, u64::from(csr) * stride);
        let _clr = self
            .emu
            .mmu_mut()
            .set_watchpoint(wp_addr, stride, true, true, false);
        if read || write {
            let _set = self
                .emu
                .mmu_mut()
                .set_watchpoint(wp_addr, stride, read, write, true);
        }
    }

    fn current_insn_matches_rv32_word(&mut self, pc: Address, word: u32, mnem: &str) -> bool {
        let mut raw = [0u8; 4];
        if self.emu.mmu_mut().read_bytes(pc, &mut raw).is_ok() && u32::from_le_bytes(raw) == word {
            return true;
        }
        let ctx = self.emu.context();
        self.emu
            .decode_at(pc, ctx)
            .is_ok_and(|d| d.mnemonic.eq_ignore_ascii_case(mnem))
    }

    /// Handle a `SoftMmu` watchpoint hit on RISC-V `csreg` space (`sret`, `mret`,
    /// custom [`RiscvCsrHandler`] watched CSRs, and `satp`/`sstatus` paging sync).
    pub(crate) fn try_handle_riscv_csr_watchpoint(
        &mut self,
        addr: Address,
        is_write: bool,
    ) -> Result<Option<EmuExit>, SysError> {
        if !self.auto_sync_paging
            && !self.riscv_mmode.mmode_traps
            && self.riscv_mmode.csr_handler.is_none()
        {
            return Ok(None);
        }
        let Some((sp, width)) = self.riscv_csr_space_and_width() else {
            return Ok(None);
        };
        if addr.space != sp {
            return Ok(None);
        }
        let stride = u64::from(width);
        let csr_u64 = addr.offset / stride;
        let base = csr_u64 * stride;
        let csr = csr_u64 as u16;
        let pc = self.emu.pc();

        if !is_write
            && self.auto_sync_paging
            && csr == CSR_SEPC
            && self.current_insn_matches_rv32_word(pc, INSN_SRET, "sret")
            && self.try_riscv_sret()
        {
            self.emu.add_icount(1);
            self.cycles = self.cycles.saturating_add(1);
            self.try_deliver_riscv_timer_irq();
            return Ok(Some(EmuExit::StepLimit));
        }

        if !is_write
            && self.riscv_mmode.mmode_traps
            && csr == CSR_MEPC
            && self.current_insn_matches_rv32_word(pc, INSN_MRET, "mret")
            && self.try_riscv_mret()
        {
            self.emu.add_icount(1);
            self.cycles = self.cycles.saturating_add(1);
            return Ok(Some(EmuExit::StepLimit));
        }

        let is_watched =
            self.riscv_mmode.csr_handler.is_some() && self.riscv_mmode.watched_csrs.contains(&csr);
        if is_watched {
            let ctx = self.emu.context();
            let (reads_csr, writes_csr) = match self.emu.decode_at(pc, ctx) {
                Ok(decoded) => {
                    let r = decoded
                        .ops
                        .iter()
                        .any(|op| op.inputs.iter().any(|v| v.space == sp && v.offset == base));
                    let w = decoded
                        .ops
                        .iter()
                        .any(|op| op.output.is_some_and(|v| v.space == sp && v.offset == base));
                    (r, w)
                }
                Err(_err) => (!is_write, is_write),
            };
            if reads_csr
                && let Some(val) = self
                    .riscv_mmode
                    .csr_handler
                    .as_deref_mut()
                    .and_then(|h| h.read_csr(csr, pc.offset))
            {
                self.write_csr_raw(sp, csr_u64, val);
            }
            let wp_addr = Address::new(sp, base);
            let _clr = self
                .emu
                .mmu_mut()
                .set_watchpoint(wp_addr, stride, true, true, false);
            let step_exit = self.step_insn_bypassing_bp(None);
            if writes_csr && matches!(step_exit, EmuExit::StepLimit) && self.emu.pc() != pc {
                let new_val = self.read_csr_raw(sp, csr_u64);
                if let Some(handler) = self.riscv_mmode.csr_handler.as_deref_mut() {
                    let _handled = handler.write_csr(csr, new_val, pc.offset);
                }
            }
            self.rearm_csr_watchpoint(sp, stride, csr);
            if self.auto_sync_paging && (csr == CSR_SSTATUS || csr == CSR_SATP) {
                let _changed = self.sync_guest_paging_regs()?;
                self.try_deliver_riscv_timer_irq();
            }
            return Ok(Some(step_exit));
        }

        if !is_write {
            let is_epc_read = (self.auto_sync_paging && csr == CSR_SEPC)
                || (self.riscv_mmode.mmode_traps && csr == CSR_MEPC);
            if !is_epc_read {
                return Ok(None);
            }
            let wp_addr = Address::new(sp, base);
            let _clr = self
                .emu
                .mmu_mut()
                .set_watchpoint(wp_addr, stride, true, false, false);
            let step_exit = self.step_insn_bypassing_bp(None);
            self.rearm_csr_watchpoint(sp, stride, csr);
            return Ok(Some(step_exit));
        }

        if !self.auto_sync_paging {
            return Ok(None);
        }
        let wp_addr = Address::new(sp, base);
        let _clr = self
            .emu
            .mmu_mut()
            .set_watchpoint(wp_addr, stride, false, true, false);
        let step_exit = self.step_insn_bypassing_bp(None);
        self.rearm_csr_watchpoint(sp, stride, csr);
        let _changed = self.sync_guest_paging_regs()?;
        self.try_deliver_riscv_timer_irq();
        Ok(Some(step_exit))
    }
}
