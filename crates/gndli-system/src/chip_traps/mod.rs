//! Architectural trap, interrupt, and return-from-exception helpers for [`Chip`] full-system
//! Linux boot (RISC-V S-mode traps/timer/`sret`/U-mode `ecall`, `x86_64` 64-bit `#PF`/`IRETQ`).

#![forbid(unsafe_code)]

mod rv32_mmode;

pub use rv32_mmode::RiscvCsrHandler;
pub(crate) use rv32_mmode::RiscvMmodeState;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_emu::MemFaultKind;

use crate::chip::Chip;
use crate::mmu::{AddressTranslator, ChipTranslator, SoftMmuPhys, TranslateRequest};
use crate::periph::{LAPIC_BASE, Lapic, PLIC_BASE, RiscvPlic};
use crate::trust::AccessKind;

const X86_FLAG_BITS: &[(&str, u32)] = &[
    ("CF", 0),
    ("PF", 2),
    ("AF", 4),
    ("ZF", 6),
    ("SF", 7),
    ("TF", 8),
    ("IF", 9),
    ("DF", 10),
    ("OF", 11),
];

const X86_VEC_GP: u8 = 13;
const X86_IDT_PRESENT_BIT: u8 = 0x80;
const X86_IDT_DPL_SHIFT: u8 = 5;
const X86_IDT_DPL_MASK: u8 = 0x03;
const X86_CPL_USER_DPL: u8 = 3;
const X86_ERR_IDT_FLAG: u64 = 2;

impl Chip {
    /// Return the shared RISC-V SBI timer comparator (`mtimecmp` equivalent).
    #[must_use]
    pub fn riscv_timer_cmp(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.riscv_timer_cmp)
    }

    pub(crate) fn riscv_csr_space(&self) -> Option<AddressSpaceId> {
        self.riscv_csr_space_and_width().map(|(id, _)| id)
    }

    pub(crate) fn riscv_csr_space_and_width(&self) -> Option<(AddressSpaceId, u32)> {
        let arch = self.emu.isa_info().arch;
        self.emu
            .isa_info()
            .spaces
            .iter()
            .find(|s| s.name.eq_ignore_ascii_case("csreg") || s.name.eq_ignore_ascii_case("csr"))
            .map(|s| {
                let width = if s.wordsize == 4 || s.wordsize == 8 {
                    s.wordsize
                } else if arch == ArchId::Riscv32 {
                    4
                } else {
                    8
                };
                (s.id, width)
            })
    }

    fn riscv_csr_width(&self) -> u32 {
        self.riscv_csr_space_and_width().map_or_else(
            || {
                if self.emu.isa_info().arch == ArchId::Riscv32 {
                    4
                } else {
                    8
                }
            },
            |(_, w)| w,
        )
    }

    pub(crate) fn read_csr_raw(&self, sp: AddressSpaceId, csr: u64) -> u64 {
        let width = self.riscv_csr_width();
        let stride = u64::from(width);
        let mut b = [0u8; 8];
        if self
            .emu
            .mmu()
            .read_phys_raw(Address::new(sp, csr * stride), &mut b[..width as usize])
            .is_ok()
        {
            u64::from_le_bytes(b)
        } else {
            0
        }
    }

    pub(crate) fn write_csr_raw(&mut self, sp: AddressSpaceId, csr: u64, val: u64) {
        let width = self.riscv_csr_width();
        let stride = u64::from(width);
        let _w = self.emu.mmu_mut().write_phys_raw(
            Address::new(sp, csr * stride),
            &val.to_le_bytes()[..width as usize],
        );
    }

    /// Refresh RISC-V PLIC input levels from mounted peripherals and update `sip.SEIP` (bit 9).
    pub(crate) fn sync_riscv_plic(&mut self) {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Riscv64 {
            return;
        }
        if !self.bus.contains(PLIC_BASE) {
            return;
        }
        let mut active = [false; 96];
        self.bus.for_each_device(|base, dev| {
            if base == PLIC_BASE {
                return;
            }
            if let Some(first) = dev.pending_irq() {
                let irqs = dev.pending_irqs();
                if irqs.len() <= 1 {
                    if let Some(slot) = active.get_mut(first as usize) {
                        *slot = true;
                    }
                } else {
                    for irq in irqs {
                        if let Some(slot) = active.get_mut(irq as usize) {
                            *slot = true;
                        }
                    }
                }
            }
        });
        let seip = if let Some(plic) = self.bus.device_as_mut::<RiscvPlic>(PLIC_BASE) {
            for (id, &lvl) in active.iter().enumerate().skip(1) {
                plic.set_irq_level(id as u32, lvl);
            }
            plic.is_context_pending(1)
        } else {
            false
        };
        if let Some(sp) = self.riscv_csr_space() {
            let mut sip = self.read_csr_raw(sp, 0x144);
            if seip {
                sip |= 1 << 9;
                self.waiting_for_irq = false;
            } else {
                sip &= !(1 << 9);
            }
            self.write_csr_raw(sp, 0x144, sip);
        }
    }

    /// Update RISC-V `sip.STIP` against `riscv_timer_cmp`, sync PLIC `sip.SEIP`, and deliver IRQs.
    pub(crate) fn update_riscv_timer(&mut self, now_ticks: u64) {
        let cmp = self.riscv_timer_cmp.load(Ordering::Relaxed);
        if now_ticks >= cmp
            && let Some(sp) = self.riscv_csr_space()
        {
            let sip = self.read_csr_raw(sp, 0x144) | (1 << 5);
            self.write_csr_raw(sp, 0x144, sip);
            self.waiting_for_irq = false;
        }
        self.sync_riscv_plic();
        self.try_deliver_riscv_timer_irq();
    }

    /// Deliver a pending RISC-V S-mode external (`SEIP`, 9) or timer (`STIP`, 5) interrupt.
    pub(crate) fn try_deliver_riscv_timer_irq(&mut self) {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::Riscv64 {
            return;
        }
        let Some(sp) = self.riscv_csr_space() else {
            return;
        };
        let pending_enabled = self.read_csr_raw(sp, 0x144) & self.read_csr_raw(sp, 0x104);
        let cause = if (pending_enabled & (1 << 9)) != 0 {
            9u64
        } else if (pending_enabled & (1 << 5)) != 0 {
            5u64
        } else {
            return;
        };
        let sstatus = self.read_csr_raw(sp, 0x100);
        let in_u_mode = self.priv_level() == 0;
        let sie_global = (sstatus & (1 << 1)) != 0;
        if !in_u_mode && !sie_global {
            return;
        }
        let _ok = self.deliver_riscv_trap_code((1u64 << 63) | cause, 0);
    }

    /// Deliver a RISC-V S-mode trap `(scause, stval)` to `stvec & !3`, updating `sepc`/`sstatus`.
    pub(crate) fn deliver_riscv_trap_code(&mut self, scause: u64, stval: u64) -> bool {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::Riscv64 {
            return false;
        }
        let Some(sp) = self.riscv_csr_space() else {
            return false;
        };
        let target = self.read_csr_raw(sp, 0x105) & !3; // stvec
        if target == 0 {
            return false;
        }
        let pc = self.emu.pc().offset;
        if target == pc {
            return false;
        }
        let mut sstatus = self.read_csr_raw(sp, 0x100);
        let old_sie = (sstatus >> 1) & 1;
        let from_s = u64::from(self.priv_level() >= 1);
        sstatus &= !((1 << 1) | (1 << 5) | (1 << 8));
        sstatus |= (old_sie << 5) | (from_s << 8); // SPIE = old SIE, SIE = 0, SPP = from_s
        self.write_csr_raw(sp, 0x100, sstatus);
        self.write_csr_raw(sp, 0x141, pc); // sepc
        self.write_csr_raw(sp, 0x142, scause); // scause
        self.write_csr_raw(sp, 0x143, stval); // stval
        self.priv_level_override = Some(1);
        self.waiting_for_irq = false;
        self.sync_mmu_mode();
        let dspace = self.default_space();
        self.emu.set_pc(Address::new(dspace, target));
        if (scause >> 63) != 0 {
            self.irq_count = self.irq_count.saturating_add(1);
        }
        true
    }

    /// Deliver a RISC-V S-mode synchronous page fault (or access fault for a post-translation
    /// unmapped physical backing address) to `stvec`.
    pub(crate) fn try_deliver_riscv_trap(
        &mut self,
        fault_addr: Address,
        kind: MemFaultKind,
        fault_is_phys: bool,
    ) -> bool {
        if !self.auto_sync_paging
            || self.emu.isa_info().arch != ArchId::Riscv64
            || fault_addr.space != self.default_space()
        {
            return self.try_deliver_riscv_mmode_mem_fault(fault_addr, kind);
        }
        let pc = self.emu.pc().offset;
        let is_fetch = fault_addr.offset == pc;
        let is_store = !is_fetch
            && (matches!(kind, MemFaultKind::NoWrite)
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
        let scause: u64 = if fault_is_phys && matches!(kind, MemFaultKind::Unmapped) {
            if is_fetch {
                1 // Instruction access fault
            } else if is_store {
                7 // Store/AMO access fault
            } else {
                5 // Load access fault
            }
        } else if is_fetch {
            12 // Instruction page fault
        } else if is_store {
            15 // Store/AMO page fault
        } else {
            13 // Load page fault
        };
        self.deliver_riscv_trap_code(scause, fault_addr.offset)
            || self.try_deliver_riscv_mmode_mem_fault(fault_addr, kind)
    }

    /// Execute architectural RISC-V `sret` when `auto_sync_paging` is active.
    pub(crate) fn try_riscv_sret(&mut self) -> bool {
        if !self.auto_sync_paging
            || self.emu.isa_info().arch != ArchId::Riscv64
            || self.priv_level() < 1
        {
            return false;
        }
        let Some(sp) = self.riscv_csr_space() else {
            return false;
        };
        let sepc = self.read_csr_raw(sp, 0x141);
        let mut sstatus = self.read_csr_raw(sp, 0x100);
        let spp = ((sstatus >> 8) & 1) != 0;
        let spie = (sstatus >> 5) & 1;
        sstatus &= !((1 << 1) | (1 << 8));
        sstatus |= (spie << 1) | (1 << 5); // SIE = SPIE, SPIE = 1, SPP = 0
        self.write_csr_raw(sp, 0x100, sstatus);
        self.priv_level_override = Some(if spp { 1 } else { 0 });
        self.sync_mmu_mode();
        let dspace = self.default_space();
        self.emu.set_pc(Address::new(dspace, sepc));
        true
    }

    pub(crate) fn translate_va_any(&mut self, va: u64, is_write: bool) -> Option<u64> {
        if !self.emu.mmu().paging_enabled() {
            return Some(va);
        }
        let tr = self.translator.clone()?;
        let req = TranslateRequest {
            vaddr: va,
            kind: if is_write {
                AccessKind::Write
            } else {
                AccessKind::Read
            },
            priv_level: self.priv_level(),
            security: self.security,
        };
        let space = self.default_space();
        let mut phys = SoftMmuPhys {
            mmu: self.emu.mmu_mut(),
            space,
        };
        match tr {
            ChipTranslator::X86(t) => match t.inner.lock() {
                Ok(mut g) => match g.translate(req, &mut phys) {
                    Ok(r) => Some(r.paddr),
                    Err(_f) => None,
                },
                Err(_p) => None,
            },
            ChipTranslator::Aarch64(t) => match t.inner.lock() {
                Ok(mut g) => match g.translate(req, &mut phys) {
                    Ok(r) => Some(r.paddr),
                    Err(_f) => None,
                },
                Err(_p) => None,
            },
            ChipTranslator::Riscv(t) => match t.inner.lock() {
                Ok(mut g) => match g.translate(req, &mut phys) {
                    Ok(r) => Some(r.paddr),
                    Err(_f) => None,
                },
                Err(_p) => None,
            },
            ChipTranslator::Armv7(t) => match t.inner.lock() {
                Ok(mut g) => match g.translate(req, &mut phys) {
                    Ok(r) => Some(r.paddr),
                    Err(_f) => None,
                },
                Err(_p) => None,
            },
            ChipTranslator::Armv7Lpae(t) => match t.inner.lock() {
                Ok(mut g) => match g.translate(req, &mut phys) {
                    Ok(r) => Some(r.paddr),
                    Err(_f) => None,
                },
                Err(_p) => None,
            },
        }
    }

    fn pack_x86_rflags(&self) -> u64 {
        let mut rf = self.read_reg_u64_opt("rflags") | 0x2;
        for &(name, bit) in X86_FLAG_BITS {
            if self.emu.isa_info().registers.by_name(name).is_some() {
                rf &= !(1u64 << bit);
                if (self.read_reg_u64_opt(name) & 1) != 0 {
                    rf |= 1u64 << bit;
                }
            }
        }
        rf
    }

    fn unpack_x86_rflags(&mut self, rf: u64) {
        let _w = self.emu.set_reg("rflags", u128::from(rf | 0x2));
        for &(name, bit) in X86_FLAG_BITS {
            if self.emu.isa_info().registers.by_name(name).is_some() {
                let _wf = self.emu.set_reg(name, u128::from((rf >> bit) & 1));
            }
        }
    }

    fn arm_x86_iret_watch(&mut self, rflags_va: u64) {
        if let Some(rf_pa) = self.translate_va_any(rflags_va, false)
            && !self.x86_iret_watches.contains(&rf_pa)
            && self.x86_iret_watches.len() < 64
        {
            let space = self.default_space();
            self.x86_iret_watches.push(rf_pa);
            let _wp =
                self.emu
                    .mmu_mut()
                    .set_watchpoint(Address::new(space, rf_pa), 1, true, false, true);
        }
    }

    fn read_x86_tss_stack(&mut self, ist: u8) -> Option<u64> {
        let (gdtr_base, tr_sel) = self.io_ports.as_ref().and_then(|r| match r.lock() {
            Ok(g) => Some((g.gdtr_base, g.tr_selector & !7)),
            Err(_p) => None,
        })?;
        if gdtr_base == 0 || tr_sel == 0 {
            return None;
        }
        let space = self.default_space();
        let mut tss_desc = [0u8; 16];
        if self
            .emu
            .mmu_mut()
            .read_bytes(
                Address::new(space, gdtr_base.wrapping_add(u64::from(tr_sel))),
                &mut tss_desc,
            )
            .is_err()
        {
            return None;
        }
        let base_lo = u64::from(u16::from_le_bytes([tss_desc[2], tss_desc[3]]));
        let base_mid = u64::from(tss_desc[4]) << 16;
        let base_hi = u64::from(tss_desc[7]) << 24;
        let base_top = u64::from(u32::from_le_bytes([
            tss_desc[8],
            tss_desc[9],
            tss_desc[10],
            tss_desc[11],
        ])) << 32;
        let tss_base = base_lo | base_mid | base_hi | base_top;
        if tss_base == 0 {
            return None;
        }
        let off = if (1..=7).contains(&ist) {
            0x24u64 + u64::from(ist - 1) * 8
        } else {
            0x04u64 // RSP0
        };
        let mut sp_buf = [0u8; 8];
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, tss_base.wrapping_add(off)), &mut sp_buf)
            .is_err()
        {
            return None;
        }
        let sp = u64::from_le_bytes(sp_buf);
        (sp != 0).then_some(sp)
    }

    /// Deliver an `x86_64` 64-bit IDT gate `vector` (with optional 8-byte `err_code`), switching
    /// to `TSS.RSP0`/`IST` on CPL3->CPL0 or IST transitions and arming an `IRETQ` watchpoint.
    pub(crate) fn try_deliver_x86_vector(&mut self, vector: u8, err_code: Option<u64>) -> bool {
        self.try_deliver_x86_vector_inner(vector, err_code, None)
    }

    fn try_deliver_x86_vector_inner(
        &mut self,
        vector: u8,
        err_code: Option<u64>,
        sw_fault_rip: Option<u64>,
    ) -> bool {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::X86_64 {
            return false;
        }
        let Some((idtr_base, idtr_limit)) = self.io_ports.as_ref().and_then(|r| match r.lock() {
            Ok(g) => Some((g.idtr_base, g.idtr_limit)),
            Err(_p) => None,
        }) else {
            return false;
        };
        let gate_off = u64::from(vector) * 16;
        if idtr_base == 0 || u64::from(idtr_limit) < gate_off + 15 {
            return false;
        }
        let space = self.default_space();
        let prev_priv = self.priv_level();
        // Temporarily switch to supervisor mode so IDT/TSS/kernel-stack writes succeed from CPL3.
        if prev_priv == 0 {
            self.priv_level_override = Some(1);
            self.sync_mmu_mode();
        }
        let restore_priv = |chip: &mut Self| {
            if prev_priv == 0 {
                chip.priv_level_override = Some(0);
                chip.sync_mmu_mode();
            }
        };
        let mut desc = [0u8; 16];
        if self
            .emu
            .mmu_mut()
            .read_bytes(
                Address::new(space, idtr_base.wrapping_add(gate_off)),
                &mut desc,
            )
            .is_err()
        {
            restore_priv(self);
            return false;
        }
        if (desc[5] & X86_IDT_PRESENT_BIT) == 0 {
            restore_priv(self);
            return false;
        }
        if let Some(fault_rip) = sw_fault_rip
            && prev_priv == 0
        {
            let dpl = (desc[5] >> X86_IDT_DPL_SHIFT) & X86_IDT_DPL_MASK;
            if dpl < X86_CPL_USER_DPL {
                restore_priv(self);
                self.emu.set_pc(Address::new(space, fault_rip));
                let gp_err = u64::from(vector) * 8 + X86_ERR_IDT_FLAG;
                return self.try_deliver_x86_vector_inner(X86_VEC_GP, Some(gp_err), None);
            }
        }
        let gate_sel = u16::from_le_bytes([desc[2], desc[3]]) & !3;
        let ist = desc[4] & 0x7;
        let lo = u64::from(u16::from_le_bytes([desc[0], desc[1]]));
        let mid = u64::from(u16::from_le_bytes([desc[6], desc[7]]));
        let hi = u64::from(u32::from_le_bytes([desc[8], desc[9], desc[10], desc[11]]));
        let handler = lo | (mid << 16) | (hi << 32);
        let rip = self.emu.pc().offset;
        if handler == 0 || handler == rip {
            restore_priv(self);
            return false;
        }
        let old_rsp = self.read_reg_u64_opt("RSP");
        let old_cs = self.read_reg_u64_opt("CS");
        let old_ss = self.read_reg_u64_opt("SS");
        let rflags = self.pack_x86_rflags();
        let target_rsp = if ist != 0 {
            self.read_x86_tss_stack(ist).unwrap_or(old_rsp)
        } else if prev_priv == 0 {
            self.read_x86_tss_stack(0).unwrap_or(old_rsp)
        } else {
            old_rsp
        };
        let frame_base = (target_rsp & !0xf).wrapping_sub(40);
        let new_rsp = if err_code.is_some() {
            frame_base.wrapping_sub(8)
        } else {
            frame_base
        };
        let mut frame = [0u8; 40];
        frame[0..8].copy_from_slice(&rip.to_le_bytes());
        frame[8..16].copy_from_slice(&old_cs.to_le_bytes());
        frame[16..24].copy_from_slice(&rflags.to_le_bytes());
        frame[24..32].copy_from_slice(&old_rsp.to_le_bytes());
        frame[32..40].copy_from_slice(&old_ss.to_le_bytes());
        if let Some(ec) = err_code
            && self
                .emu
                .mmu_mut()
                .write_bytes(Address::new(space, new_rsp), &ec.to_le_bytes())
                .is_err()
        {
            restore_priv(self);
            return false;
        }
        if self
            .emu
            .mmu_mut()
            .write_bytes(Address::new(space, frame_base), &frame)
            .is_err()
        {
            restore_priv(self);
            return false;
        }
        self.arm_x86_iret_watch(frame_base.wrapping_add(16));
        let _w_rsp = self.emu.set_reg("RSP", u128::from(new_rsp));
        if gate_sel != 0 {
            let _w_cs = self.emu.set_reg("CS", u128::from(gate_sel));
        }
        if prev_priv == 0 || ist != 0 {
            let _w_ss = self.emu.set_reg("SS", 0);
        }
        if (desc[5] & 0x0f) == 0x0e {
            // Interrupt gate clears IF; trap gate (0x0f) leaves IF unchanged.
            let _w_if = self.emu.set_reg("IF", 0);
        }
        self.waiting_for_irq = false;
        self.emu.set_pc(Address::new(space, handler));
        true
    }

    /// Execute an architectural 64-bit 5-qword `IRETQ` (`RIP`, `CS`, `RFLAGS`, `RSP`, `SS`),
    /// updating privilege level and unpacked `RFLAGS` bits.
    pub(crate) fn exec_x86_iretq(&mut self) -> bool {
        if self.priv_level() == 0 {
            return self.try_deliver_x86_vector(X86_VEC_GP, Some(0));
        }
        let space = self.default_space();
        let rsp = self.read_reg_u64_opt("RSP");
        // Disarm any one-shot RFLAGS watchpoint on this frame so it does not linger after IRETQ.
        if let Some(rf_pa) = self.translate_va_any(rsp.wrapping_add(16), false)
            && let Some(pos) = self.x86_iret_watches.iter().position(|&p| p == rf_pa)
        {
            let _rem = self.x86_iret_watches.remove(pos);
            let _clr = self.emu.mmu_mut().set_watchpoint(
                Address::new(space, rf_pa),
                1,
                true,
                false,
                false,
            );
            let _re = self.reapply_watchpoints_in_range(rf_pa, 1);
        }
        let mut buf = [0u8; 40];
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, rsp), &mut buf)
            .is_err()
        {
            return false;
        }
        let rip = u64::from_le_bytes(buf[0..8].try_into().unwrap_or([0; 8]));
        let cs = u64::from_le_bytes(buf[8..16].try_into().unwrap_or([0; 8]));
        let rf = u64::from_le_bytes(buf[16..24].try_into().unwrap_or([0; 8]));
        let new_rsp = u64::from_le_bytes(buf[24..32].try_into().unwrap_or([0; 8]));
        let ss = u64::from_le_bytes(buf[32..40].try_into().unwrap_or([0; 8]));
        if !is_x86_canonical(rip) || !is_x86_canonical(new_rsp) {
            return self.try_deliver_x86_vector(X86_VEC_GP, Some(0));
        }
        let _w1 = self.emu.set_reg("CS", u128::from(cs & 0xffff));
        let _w2 = self.emu.set_reg("SS", u128::from(ss & 0xffff));
        let _w3 = self.emu.set_reg("RSP", u128::from(new_rsp));
        self.unpack_x86_rflags(rf);
        self.priv_level_override = Some(if (cs & 3) == 3 { 0 } else { 1 });
        self.sync_mmu_mode();
        self.emu.set_pc(Address::new(space, rip));
        self.emu.add_icount(1);
        self.cycles = self.cycles.saturating_add(1);
        if (rf & (1 << 9)) != 0 {
            self.try_deliver_x86_irq();
        }
        true
    }

    fn register_x86_iret_pc(&mut self, iret_pc: u64) {
        if self.priv_level() == 0 {
            return;
        }
        let inserted = self.io_ports.as_ref().is_some_and(|r| {
            r.lock().is_ok_and(|mut g| {
                if g.x86_iret_pcs.contains(&iret_pc) || g.x86_iret_pcs.len() >= 128 {
                    false
                } else {
                    g.x86_iret_pcs.push(iret_pc);
                    true
                }
            })
        });
        if inserted {
            let space = self.default_space();
            self.emu.add_breakpoint(Address::new(space, iret_pc));
        }
    }

    /// Remove all internal `IRETQ` breakpoints previously registered on `self.emu`.
    pub(crate) fn clear_x86_iret_breakpoints(&mut self) {
        let pcs: Vec<u64> = match &self.io_ports {
            Some(r) => match r.lock() {
                Ok(mut g) => std::mem::take(&mut g.x86_iret_pcs),
                Err(_p) => Vec::new(),
            },
            None => Vec::new(),
        };
        let space = self.default_space();
        for pc in pcs {
            let _rem = self.emu.remove_breakpoint(Address::new(space, pc));
        }
    }

    /// Re-apply internal `IRETQ` breakpoints recorded in `IoPortRouter` (e.g. after `restore`).
    pub(crate) fn sync_x86_iret_breakpoints(&mut self) {
        let pcs: Vec<u64> = match &self.io_ports {
            Some(r) => match r.lock() {
                Ok(g) => g.x86_iret_pcs.clone(),
                Err(_p) => Vec::new(),
            },
            None => Vec::new(),
        };
        let space = self.default_space();
        for pc in pcs {
            self.emu.add_breakpoint(Address::new(space, pc));
        }
    }

    /// Walk decoded instruction boundaries starting at `start` (up to `max_bytes`) and register
    /// any `IRETQ` (`48 cf`) instruction for exact 5-qword interception.
    pub(crate) fn register_x86_iret_near(&mut self, start: u64, max_bytes: u64) {
        let space = self.default_space();
        let ctx = self.emu.context();
        let mut off = 0u64;
        while off < max_bytes {
            let va = start.wrapping_add(off);
            let Ok(d) = self.emu.decode_at(Address::new(space, va), ctx) else {
                off += 1;
                continue;
            };
            if d.mnemonic.eq_ignore_ascii_case("IRETQ") {
                self.register_x86_iret_pc(va);
            }
            off = off.saturating_add(u64::from(d.len.max(1)));
        }
    }

    /// Deliver `x86_64` `#BP` (vector 3, trap with saved `RIP = bp_addr + 1`) via `IDTR`, or
    /// execute an intercepted 5-qword `IRETQ` breakpoint registered via [`Self::register_x86_iret_pc`].
    pub(crate) fn try_deliver_x86_bp(&mut self, bp_addr: u64) -> bool {
        if !self.auto_sync_paging || self.emu.isa_info().arch != ArchId::X86_64 {
            return false;
        }
        let is_iret = self
            .io_ports
            .as_ref()
            .is_some_and(|r| r.lock().is_ok_and(|g| g.x86_iret_pcs.contains(&bp_addr)));
        if is_iret {
            if self.priv_level() == 0 {
                // Never execute a kernel `IRETQ` interception from CPL3 (fail closed).
                return false;
            }
            let space = self.default_space();
            let ctx = self.emu.context();
            let mut op2 = [0u8; 2];
            let still_iretq = self
                .emu
                .mmu_mut()
                .read_bytes(Address::new(space, bp_addr), &mut op2)
                .is_ok()
                && (op2[0] & 0xf8) == 0x48
                && op2[1] == 0xcf
                && self
                    .emu
                    .decode_at(Address::new(space, bp_addr), ctx)
                    .is_ok_and(|d| d.mnemonic.eq_ignore_ascii_case("IRETQ"));
            if !still_iretq {
                if let Some(ref router) = self.io_ports
                    && let Ok(mut g) = router.lock()
                {
                    g.x86_iret_pcs.retain(|&p| p != bp_addr);
                }
                let _rem = self.emu.remove_breakpoint(Address::new(space, bp_addr));
                return true;
            }
            return self.exec_x86_iretq();
        }
        // Only treat architectural `INT3` (0xcc) as a guest `#BP` trap; debugger breakpoints stop.
        let space = self.default_space();
        let mut op = [0u8; 1];
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, bp_addr), &mut op)
            .is_err()
            || op[0] != 0xcc
        {
            return false;
        }
        self.emu
            .set_pc(Address::new(space, bp_addr.wrapping_add(1)));
        if self.try_deliver_x86_vector(3, None) {
            true
        } else {
            self.emu.set_pc(Address::new(space, bp_addr));
            false
        }
    }

    /// Deliver `x86_64` `INT imm8` (trap with saved `RIP = next_addr`) via `IDTR`.
    pub(crate) fn handle_x86_swi(
        &mut self,
        vector: u8,
        next_addr: u64,
    ) -> Option<crate::error::SysExit> {
        let space = self.default_space();
        let saved = self.emu.pc().offset;
        self.emu.set_pc(Address::new(space, next_addr));
        if self.try_deliver_x86_vector_inner(vector, None, Some(saved)) {
            None
        } else {
            self.emu.set_pc(Address::new(space, saved));
            Some(crate::error::SysExit::Breakpoint {
                chip: self.id,
                addr: Address::new(space, saved),
            })
        }
    }

    /// Deliver `x86_64` `#UD` (vector 6, fault with saved `RIP = pc`) via `IDTR`.
    pub(crate) fn handle_x86_ud(&mut self) -> Option<crate::error::SysExit> {
        if self.try_deliver_x86_vector(6, None) {
            None
        } else {
            Some(crate::error::SysExit::UnmodeledAccess {
                chip: self.id,
                addr: self.emu.pc().offset,
                size: 0,
                component: "invalidInstructionException".to_string(),
            })
        }
    }

    /// Deliver a full 48-byte `x86_64` `#PF` (vector 14) exception frame via `IDTR`, arming a
    /// one-shot `READ_WATCH` on the `RFLAGS` slot so `IRETQ` pops all 5 qwords (`RIP`, `CS`,
    /// `RFLAGS`, `RSP`, `SS`) instead of Ghidra's 3-qword `:IRETQ` P-code.
    pub(crate) fn try_deliver_x86_pf(&mut self, fault_addr: Address, kind: MemFaultKind) -> bool {
        if !self.auto_sync_paging
            || self.emu.isa_info().arch != ArchId::X86_64
            || fault_addr.space != self.default_space()
        {
            return false;
        }
        let space = self.default_space();
        let rip = self.emu.pc().offset;
        let is_write = matches!(kind, MemFaultKind::NoWrite)
            || (matches!(
                kind,
                MemFaultKind::Unmapped | MemFaultKind::PermissionDenied
            ) && self
                .inspect_faulting_mem_insn(Address::new(space, rip), space, fault_addr.offset)
                .is_some_and(|(w, _, _)| w));
        let mut err_code = 0u64;
        if !matches!(kind, MemFaultKind::Unmapped) {
            err_code |= 1 << 0; // P
        }
        if is_write {
            err_code |= 1 << 1; // W/R
        }
        if self.priv_level() == 0 {
            err_code |= 1 << 2; // U/S
        }
        if fault_addr.offset == rip {
            err_code |= 1 << 4; // I/D
        }
        let delivered = self.try_deliver_x86_vector(14, Some(err_code));
        if delivered {
            let _w_cr2 = self.emu.set_reg("CR2", u128::from(fault_addr.offset));
        }
        delivered
    }

    /// Deliver a pending `x86_64` LAPIC or legacy 8259A PIC interrupt when `IF == 1`.
    pub(crate) fn try_deliver_x86_irq(&mut self) {
        if !self.auto_sync_paging || self.halted || self.emu.isa_info().arch != ArchId::X86_64 {
            return;
        }
        if (self.read_reg_u64_opt("IF") & 1) == 0 {
            return;
        }
        let candidate = if let Some(v) = self
            .bus
            .device_as::<Lapic>(LAPIC_BASE)
            .and_then(|l| crate::bus::Peripheral::pending_irq(l).map(|p| p as u8))
        {
            (v, true)
        } else if let Some(v) = self.io_ports.as_ref().and_then(|r| match r.lock() {
            Ok(g) => g.peek_pending_pic_vector(),
            Err(_p) => None,
        }) {
            (v, false)
        } else {
            return;
        };
        let (vec, from_lapic) = candidate;
        if self.try_deliver_x86_vector(vec, None) {
            if from_lapic {
                if let Some(lapic) = self.bus.device_as_mut::<Lapic>(LAPIC_BASE) {
                    let _taken = lapic.take_pending_vector();
                }
            } else if let Some(ref router) = self.io_ports
                && let Ok(mut g) = router.lock()
            {
                let _taken = g.take_pending_pic_vector();
            }
            self.last_delivered_irq = Some(u32::from(vec));
            self.irq_count = self.irq_count.saturating_add(1);
        }
    }

    /// Execute architectural `x86_64` `SYSCALL` using `IA32_STAR`/`LSTAR`/`FMASK`.
    pub(crate) fn handle_x86_syscall(&mut self, next_addr: u64) {
        let Some((star, lstar, fmask)) = self.io_ports.as_ref().and_then(|r| match r.lock() {
            Ok(g) => Some((
                g.rdmsr(0xc000_0081),
                g.rdmsr(0xc000_0082),
                g.rdmsr(0xc000_0084),
            )),
            Err(_p) => None,
        }) else {
            return;
        };
        let space = self.default_space();
        if lstar == 0 {
            if !self.try_deliver_x86_vector(6, None) {
                self.emu.set_pc(Address::new(space, next_addr));
            }
            return;
        }
        let rf = self.pack_x86_rflags();
        let cs = ((star >> 32) & 0xffff) & !3;
        let ss = cs.wrapping_add(8);
        let _w_rcx = self.emu.set_reg("RCX", u128::from(next_addr));
        let _w_r11 = self.emu.set_reg("R11", u128::from(rf));
        let _w_cs = self.emu.set_reg("CS", u128::from(cs));
        let _w_ss = self.emu.set_reg("SS", u128::from(ss));
        self.unpack_x86_rflags(rf & !fmask);
        self.priv_level_override = Some(1);
        self.sync_mmu_mode();
        self.emu.set_pc(Address::new(space, lstar));
    }

    /// Execute architectural `x86_64` 64-bit `SYSRET` using `IA32_STAR`, `RCX`, and `R11`.
    pub(crate) fn handle_x86_sysret(&mut self) -> Option<crate::error::SysExit> {
        if self.priv_level() == 0 {
            return if self.try_deliver_x86_vector(X86_VEC_GP, Some(0)) {
                None
            } else {
                Some(crate::error::SysExit::UnmodeledAccess {
                    chip: self.id,
                    addr: self.emu.pc().offset,
                    size: 0,
                    component: "sysretPrivilegeViolation".to_string(),
                })
            };
        }
        let star = self
            .io_ports
            .as_ref()
            .and_then(|r| match r.lock() {
                Ok(g) => Some(g.rdmsr(0xc000_0081)),
                Err(_p) => None,
            })
            .unwrap_or(0);
        let base = (star >> 48) & 0xffff;
        let cs = base.wrapping_add(16) | 3;
        let ss = base.wrapping_add(8) | 3;
        let rcx = self.read_reg_u64_opt("RCX");
        let r11 = self.read_reg_u64_opt("R11");
        if !is_x86_canonical(rcx) {
            return if self.try_deliver_x86_vector(X86_VEC_GP, Some(0)) {
                None
            } else {
                Some(crate::error::SysExit::TrustViolation {
                    chip: self.id,
                    addr: self.emu.pc().offset,
                    initiator: crate::trust::InitiatorId::Cpu(self.id),
                    security: self.security,
                    reason: "non-canonical RCX in SYSRET (#GP(0))".to_string(),
                })
            };
        }
        let _w_cs = self.emu.set_reg("CS", u128::from(cs));
        let _w_ss = self.emu.set_reg("SS", u128::from(ss));
        self.unpack_x86_rflags((r11 & 0x003c_7fd7) | 0x2);
        self.priv_level_override = Some(0);
        self.sync_mmu_mode();
        let space = self.default_space();
        self.emu.set_pc(Address::new(space, rcx));
        self.try_deliver_x86_irq();
        None
    }

    /// Execute `SWAPGS` and, when immediately followed by `IRETQ` (`48 cf`), arm an `IRETQ`
    /// watchpoint on `[RSP + 16]` so user-return frames built by `execve`/`fork` pop 5 qwords.
    pub(crate) fn handle_x86_swapgs(&mut self, next_addr: u64) -> Option<crate::error::SysExit> {
        const MSR_KERNEL_GS_BASE: u32 = 0xc000_0102;
        let space = self.default_space();
        if self.priv_level() == 0 {
            return if self.try_deliver_x86_vector(X86_VEC_GP, Some(0)) {
                None
            } else {
                Some(crate::error::SysExit::TrustViolation {
                    chip: self.id,
                    addr: self.emu.pc().offset,
                    initiator: crate::trust::InitiatorId::Cpu(self.id),
                    security: self.security,
                    reason: "SWAPGS denied at CPL3 (#GP(0))".to_string(),
                })
            };
        }
        if let Some(ref router) = self.io_ports
            && let Ok(mut g) = router.lock()
        {
            let kgs = g.rdmsr(MSR_KERNEL_GS_BASE);
            let cur = self.emu.cpu().seg_bases.gs_base;
            self.emu.cpu_mut().seg_bases.gs_base = kgs;
            g.wrmsr(MSR_KERNEL_GS_BASE, cur);
        }
        self.register_x86_iret_near(next_addr, 64);
        let mut cs_buf = [0u8; 8];
        let rsp = self.read_reg_u64_opt("RSP");
        if self
            .emu
            .mmu_mut()
            .read_bytes(Address::new(space, rsp.wrapping_add(8)), &mut cs_buf)
            .is_ok()
            && {
                let cs = u64::from_le_bytes(cs_buf);
                (cs & 3) == 3 && cs <= 0xffff
            }
        {
            self.arm_x86_iret_watch(rsp.wrapping_add(16));
        }
        self.emu.set_pc(Address::new(space, next_addr));
        None
    }

    /// Intercept a `READ_WATCH` placed on an `x86_64` exception frame's `RFLAGS` slot.
    ///
    /// `pa` is the physical address reported directly by `SoftMmu` in `EmuExit::Watchpoint`.
    pub(crate) fn try_handle_x86_iret_watch(&mut self, pa: u64) -> Option<gndli_emu::EmuExit> {
        if self.x86_iret_watches.is_empty() {
            return None;
        }
        let pos = self.x86_iret_watches.iter().position(|&p| p == pa)?;
        let space = self.default_space();
        let pc = self.emu.pc();
        let ctx = self.emu.context();
        let is_iretq = self
            .emu
            .decode_at(pc, ctx)
            .is_ok_and(|d| d.mnemonic.eq_ignore_ascii_case("IRETQ"));
        let prev_priv = self.priv_level();
        if is_iretq && prev_priv == 0 {
            return self
                .try_deliver_x86_vector(X86_VEC_GP, Some(0))
                .then_some(gndli_emu::EmuExit::StepLimit);
        }
        let _clr =
            self.emu
                .mmu_mut()
                .set_watchpoint(Address::new(space, pa), 1, true, false, false);
        if is_iretq {
            let _rem = self.x86_iret_watches.remove(pos);
            let _re = self.reapply_watchpoints_in_range(pa, 1);
            self.register_x86_iret_pc(pc.offset);
            if self.exec_x86_iretq() {
                return Some(gndli_emu::EmuExit::StepLimit);
            }
        }
        let rsp_before = self.read_reg_u64_opt("RSP");
        let step_exit = self.emu.step_insn();
        let rsp_after = self.read_reg_u64_opt("RSP");
        // Track exception-frame copies (e.g. `asm_exc_int3` pushing 6 qwords down by 48 bytes
        // to insert an `int3_emulate_call` gap) so `IRETQ` still fires on the copied `RFLAGS`.
        if prev_priv != 0 && rsp_after == rsp_before.wrapping_sub(8) {
            self.arm_x86_iret_watch(rsp_after);
        }
        let _rearm =
            self.emu
                .mmu_mut()
                .set_watchpoint(Address::new(space, pa), 1, true, false, true);
        Some(step_exit)
    }
}

#[inline]
const fn is_x86_canonical(addr: u64) -> bool {
    let top = (addr as i64) >> 47;
    top == 0 || top == -1
}
