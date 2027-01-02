//! Fast bulk `x86_64` `REP STOS{B,W,D,Q}` / `REP MOVS{B,W,D,Q}` Tier-0 execution and
//! zero-clone decode / cold-block stepping helpers split from `interp/mod.rs` to keep every
//! module strictly under `1,200` LOC.

use std::sync::Arc;

use gndli_core::{Address, ArchId, Varnode};
use gndli_sleigh::{ContextState, DecodedInst, PcodeOp};

use crate::error::EmuExit;
use crate::mem::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE};
use crate::value::{Value, validate_width};

use super::{Emulator, StepOutcome};

const REP_CHUNK_BYTES: usize = PAGE_SIZE;
const COLD_BLOCK_MAX_INSNS: usize = 32;

/// Outcome of attempting a fast bulk `x86_64` `REP` string operation.
pub(super) enum RepFastResult {
    /// Not eligible for the fast path; execute the normal P-Code loop.
    NotApplicable,
    /// Completed `steps` full iterations in bulk; caller must continue with remaining P-Code
    /// (for example after encountering a page boundary miss, fault, watchpoint, or overlap).
    Partial(u64),
    /// Finished (either `RCX == 0` with budget left, or budget exhausted).
    Done(StepOutcome),
}

#[derive(Clone, Copy)]
enum RepKind {
    Stos(usize),
    Movs(usize),
}

struct RepRegs {
    rcx: Varnode,
    rdi: Varnode,
    rsi: Varnode,
    rax: Varnode,
    df: Varnode,
}

#[inline]
pub(super) fn is_fast_x64_rep(decoded: &DecodedInst) -> bool {
    classify_x64_rep(decoded).is_some()
}

fn classify_x64_rep(decoded: &DecodedInst) -> Option<RepKind> {
    match decoded.mnemonic.as_str() {
        "STOSB.REP" if decoded.ops.len() == 11 && decoded.operands_text == "RDI" => {
            Some(RepKind::Stos(1))
        }
        "STOSW.REP" if decoded.ops.len() == 11 && decoded.operands_text == "RDI" => {
            Some(RepKind::Stos(2))
        }
        "STOSD.REP" if decoded.ops.len() == 11 && decoded.operands_text == "RDI" => {
            Some(RepKind::Stos(4))
        }
        "STOSQ.REP" if decoded.ops.len() == 11 && decoded.operands_text == "RDI" => {
            Some(RepKind::Stos(8))
        }
        "MOVSB.REP" if decoded.ops.len() == 17 && decoded.operands_text == "RDI,RSI" => {
            Some(RepKind::Movs(1))
        }
        "MOVSW.REP" if decoded.ops.len() == 17 && decoded.operands_text == "RDI,RSI" => {
            Some(RepKind::Movs(2))
        }
        "MOVSD.REP" if decoded.ops.len() == 17 && decoded.operands_text == "RDI,RSI" => {
            Some(RepKind::Movs(4))
        }
        "MOVSQ.REP" if decoded.ops.len() == 17 && decoded.operands_text == "RDI,RSI" => {
            Some(RepKind::Movs(8))
        }
        _ => None,
    }
}

fn lookup_rep_regs(emu: &Emulator) -> Option<RepRegs> {
    let regs = &emu.info.registers;
    Some(RepRegs {
        rcx: regs.varnode_by_name("RCX")?,
        rdi: regs.varnode_by_name("RDI")?,
        rsi: regs.varnode_by_name("RSI")?,
        rax: regs.varnode_by_name("RAX")?,
        df: regs.varnode_by_name("DF")?,
    })
}

fn fill_pattern(dst: &mut [u8], elem: usize, rax: u64) {
    let pat = rax.to_le_bytes();
    match elem {
        1 => dst.fill(pat[0]),
        2 => {
            for chunk in dst.as_chunks_mut::<2>().0 {
                chunk.copy_from_slice(&pat[..2]);
            }
        }
        4 => {
            for chunk in dst.as_chunks_mut::<4>().0 {
                chunk.copy_from_slice(&pat[..4]);
            }
        }
        8 => {
            for chunk in dst.as_chunks_mut::<8>().0 {
                chunk.copy_from_slice(&pat);
            }
        }
        _ => {}
    }
}

fn write_u64_reg(emu: &mut Emulator, vn: Varnode, val: u64) {
    if let Ok(len) = validate_width(vn.size as usize) {
        let _ok = emu.cpu.write_varnode(vn, &Value::from_u64(val, len));
    }
}

pub(super) fn decoded_is_block_terminator(
    decoded: &DecodedInst,
    const_space: gndli_core::AddressSpaceId,
) -> bool {
    if decoded.delay_slot_bytes != 0 || !decoded.context_commits.is_empty() {
        return true;
    }
    let inst_next = decoded.fallthrough_addr().offset;
    let op_count = decoded.ops.len();
    for (idx, op) in decoded.ops.iter().enumerate() {
        match op.op {
            PcodeOp::Call | PcodeOp::CallInd | PcodeOp::BranchInd | PcodeOp::Return => return true,
            PcodeOp::Branch | PcodeOp::CBranch => {
                if let Some(target) = op.inputs.first() {
                    if target.space == const_space {
                        continue;
                    }
                    if idx + 1 < op_count
                        && target.space == decoded.addr.space
                        && target.offset == inst_next
                    {
                        continue;
                    }
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

impl Emulator {
    /// Fetch and decode one instruction at `(addr, ctx)`, returning the shared `Arc<DecodedInst>`
    /// directly from the verified decode cache without cloning strings or P-Code vectors.
    ///
    /// # Errors
    /// Returns [`EmuExit`] if the fetch faults or decoding fails.
    pub fn decode_at_shared(
        &mut self,
        addr: Address,
        ctx: ContextState,
    ) -> Result<Arc<DecodedInst>, EmuExit> {
        self.decode_cached(addr, ctx)
    }

    /// Execute a single guest instruction at the current PC, giving multi-iteration `REP`
    /// instructions up to `max_steps` iterations before returning [`EmuExit::StepLimit`].
    pub fn step_insn_with_budget(&mut self, max_steps: u64) -> EmuExit {
        if max_steps == 0 {
            return EmuExit::StepLimit;
        }
        if self.cpu.halted {
            return EmuExit::Halted;
        }
        let pc = self.cpu.pc;
        if let Some(ex) = self.extras.as_deref_mut()
            && let Some(exit_or_hit) =
                ex.try_dispatch_alloc(pc, &mut self.cpu, &mut self.mmu, &self.info)
        {
            return match exit_or_hit {
                Ok(()) => {
                    self.ignore_bp_once = false;
                    EmuExit::StepLimit
                }
                Err(exit) => exit,
            };
        }
        if !self.ignore_bp_once && self.breakpoints.contains(&pc) {
            self.ignore_bp_once = true;
            if let Some(bus) = self.extras.as_deref().and_then(|e| e.vmi.as_ref()) {
                bus.publish(&crate::vmi::VmiEvent::Breakpoint(pc));
            }
            return EmuExit::Breakpoint(pc);
        }
        self.ignore_bp_once = false;
        let entry = match self.decode_cached_meta(pc, self.cpu.context) {
            Ok(d) => d,
            Err(exit) => return exit,
        };
        let decoded = entry.inst;
        if self.config.mark_executed_code {
            let span = u64::from(decoded.len) + u64::from(decoded.delay_slot_bytes);
            if let Err(fault) = self.mmu.mark_code_range(pc, span) {
                return self.upgrade_mem_fault(fault);
            }
        }
        match self.exec_decoded_inner(&decoded, max_steps, None, entry.meta) {
            StepOutcome::Continue(_used) => EmuExit::StepLimit,
            StepOutcome::Stop(_used, exit) => exit,
        }
    }

    /// Execute straight-line cold instructions up to `max_steps` (and at most 32 instructions),
    /// stopping at the first block terminator, `REP` step limit, context/MMU-mode/paging change,
    /// exclusive monitor activation, shadow enablement, breakpoint, or architectural exit.
    pub fn step_cold_block_bounded(&mut self, max_steps: u64) -> EmuExit {
        let mut remaining = max_steps;
        if remaining == 0 {
            return EmuExit::StepLimit;
        }
        if self.cpu.halted {
            return EmuExit::Halted;
        }
        let start_space = self.info.default_space;
        let start_ctx = self.cpu.context;
        let start_mode = self.mmu.current_mmu_mode();
        let start_paging = self.mmu.paging_enabled();
        for _ in 0..COLD_BLOCK_MAX_INSNS {
            if remaining == 0 || self.cpu.halted {
                break;
            }
            let pc = self.cpu.pc;
            if pc.space != start_space
                || self.cpu.context != start_ctx
                || self.mmu.current_mmu_mode() != start_mode
                || self.mmu.paging_enabled() != start_paging
                || self.cpu.exclusive.valid
                || self.shadow.mode().is_enabled()
            {
                break;
            }
            if let Some(ex) = self.extras.as_deref_mut()
                && let Some(exit_or_hit) =
                    ex.try_dispatch_alloc(pc, &mut self.cpu, &mut self.mmu, &self.info)
            {
                return match exit_or_hit {
                    Ok(()) => {
                        self.ignore_bp_once = false;
                        EmuExit::StepLimit
                    }
                    Err(exit) => exit,
                };
            }
            if !self.ignore_bp_once && self.breakpoints.contains(&pc) {
                self.ignore_bp_once = true;
                if let Some(bus) = self.extras.as_deref().and_then(|e| e.vmi.as_ref()) {
                    bus.publish(&crate::vmi::VmiEvent::Breakpoint(pc));
                }
                return EmuExit::Breakpoint(pc);
            }
            self.ignore_bp_once = false;
            let entry = match self.decode_cached_meta(pc, self.cpu.context) {
                Ok(d) => d,
                Err(exit) => return exit,
            };
            let decoded = entry.inst;
            if self.config.mark_executed_code {
                let span = u64::from(decoded.len) + u64::from(decoded.delay_slot_bytes);
                if let Err(fault) = self.mmu.mark_code_range(pc, span) {
                    return self.upgrade_mem_fault(fault);
                }
            }
            let is_term = entry.meta.is_block_term();
            match self.exec_decoded_inner(&decoded, remaining, None, entry.meta) {
                StepOutcome::Continue(used) => {
                    remaining = remaining.saturating_sub(used);
                    if is_term {
                        break;
                    }
                }
                StepOutcome::Stop(_used, exit) => return exit,
            }
        }
        EmuExit::StepLimit
    }

    /// Page-chunked fast path for 64-bit-addressed `x86_64` `REP STOS*`/`REP MOVS*` with `DF == 0`.
    ///
    /// Preserves exact `icount`, `pc`, `RCX`, `RDI`, `RSI`, CoW, dirty-log, watchpoint, SMC, and
    /// fault semantics by breaking out to the exact P-Code loop before any element whose page is
    /// not immediately accessible via `SoftMmu::fast_page_{read,write}` or on forward overlap.
    pub(super) fn try_fast_x86_rep(
        &mut self,
        decoded: &DecodedInst,
        addr: Address,
        inst_next: Address,
        budget: u64,
        has_trace: bool,
    ) -> RepFastResult {
        if self.info.arch != ArchId::X86_64
            || self.info.addr_bits != 64
            || budget < 2
            || has_trace
            || self
                .injector
                .as_deref()
                .is_some_and(crate::sanitizer::CodeInjector::is_active)
            || self.shadow.mode().is_enabled()
            || self.config.mark_executed_code
            || self.config.stop_on_smc
            || self.config.sanitizers.msan_uninit
            || self.config.sanitizers.asan_heap
        {
            return RepFastResult::NotApplicable;
        }
        let Some(kind) = classify_x64_rep(decoded) else {
            return RepFastResult::NotApplicable;
        };
        let Some(regs) = lookup_rep_regs(self) else {
            return RepFastResult::NotApplicable;
        };
        // Verify 64-bit addressing (no 0x67 override) and default RAM space without segment bases.
        let space = self.info.default_space;
        if decoded.ops[0].op != PcodeOp::IntEqual
            || decoded.ops[0].inputs.first().copied() != Some(regs.rcx)
            || decoded.ops[3].op != PcodeOp::Copy
            || decoded.ops[3].inputs.first().copied() != Some(regs.rdi)
        {
            return RepFastResult::NotApplicable;
        }
        let (store_idx, load_idx) = match kind {
            RepKind::Stos(_) => (9usize, None),
            RepKind::Movs(_) => {
                if decoded.ops[8].op != PcodeOp::Copy
                    || decoded.ops[8].inputs.first().copied() != Some(regs.rsi)
                {
                    return RepFastResult::NotApplicable;
                }
                (15usize, Some(13usize))
            }
        };
        if decoded.ops[store_idx].op != PcodeOp::Store
            || decoded.ops[store_idx].target_space != Some(space)
        {
            return RepFastResult::NotApplicable;
        }
        if let Some(li) = load_idx
            && (decoded.ops[li].op != PcodeOp::Load || decoded.ops[li].target_space != Some(space))
        {
            return RepFastResult::NotApplicable;
        }
        let Ok(df_val) = self.cpu.read_varnode(regs.df) else {
            return RepFastResult::NotApplicable;
        };
        let df_raw = df_val.as_u64();
        if df_raw > 1 {
            return RepFastResult::NotApplicable;
        }
        let backward = df_raw == 1;
        let Ok(rcx_val) = self.cpu.read_varnode(regs.rcx) else {
            return RepFastResult::NotApplicable;
        };
        let mut rcx = rcx_val.as_u64();
        if rcx == 0 {
            return RepFastResult::NotApplicable;
        }
        let Ok(rdi_val) = self.cpu.read_varnode(regs.rdi) else {
            return RepFastResult::NotApplicable;
        };
        let mut rdi = rdi_val.as_u64();
        let mut rsi = 0u64;
        let rax = if matches!(kind, RepKind::Stos(_)) {
            match self.cpu.read_varnode(regs.rax) {
                Ok(v) => v.as_u64(),
                Err(_err) => return RepFastResult::NotApplicable,
            }
        } else {
            match self.cpu.read_varnode(regs.rsi) {
                Ok(v) => {
                    rsi = v.as_u64();
                    0
                }
                Err(_err) => return RepFastResult::NotApplicable,
            }
        };

        let elem = match kind {
            RepKind::Stos(e) | RepKind::Movs(e) => e,
        };
        let elem_u64 = elem as u64;
        let mut done: u64 = 0;
        let mut scratch = [0u8; REP_CHUNK_BYTES];

        while rcx > 0 && done < budget {
            let dst_off = (rdi & PAGE_MASK) as usize;
            let dst_pfn = rdi >> PAGE_SHIFT;
            let max_dst = if backward {
                if dst_off + elem > PAGE_SIZE {
                    0
                } else {
                    dst_off / elem + 1
                }
            } else {
                (PAGE_SIZE - dst_off) / elem
            };
            let rem = rcx.min(budget - done);
            let mut n = (max_dst as u64).min(rem) as usize;
            if n == 0 {
                break;
            }
            match kind {
                RepKind::Stos(_) => {
                    let Some(page) = self.mmu.fast_page_write(space, dst_pfn) else {
                        break;
                    };
                    let bytes = n * elem;
                    let dst_start = if backward {
                        dst_off + elem - bytes
                    } else {
                        dst_off
                    };
                    fill_pattern(&mut page.data[dst_start..dst_start + bytes], elem, rax);
                }
                RepKind::Movs(_) => {
                    let src_off = (rsi & PAGE_MASK) as usize;
                    let src_pfn = rsi >> PAGE_SHIFT;
                    let max_src = if backward {
                        if src_off + elem > PAGE_SIZE {
                            0
                        } else {
                            src_off / elem + 1
                        }
                    } else {
                        (PAGE_SIZE - src_off) / elem
                    };
                    n = n.min(max_src);
                    if n == 0 {
                        break;
                    }
                    let bytes = n * elem;
                    let dst_start = if backward {
                        dst_off + elem - bytes
                    } else {
                        dst_off
                    };
                    let src_start = if backward {
                        src_off + elem - bytes
                    } else {
                        src_off
                    };
                    // Reject self-replicating overlap (forward when `dst` sits strictly inside
                    // `(src, src+bytes)`, backward when `src` sits strictly inside
                    // `(dst, dst+bytes)`). Under live paging, check backing `PageData` identity so
                    // distinct physical pages (e.g. `bzImage` relocation) stay on the fast path.
                    let offsets_overlap = if backward {
                        dst_start < src_start && src_start < dst_start + bytes
                    } else {
                        dst_start > src_start && dst_start < src_start + bytes
                    };
                    let Some(src_page) = self.mmu.fast_page_read(space, src_pfn) else {
                        break;
                    };
                    if offsets_overlap {
                        let may_alias = if dst_pfn == src_pfn {
                            true
                        } else if self.mmu.paging_enabled() {
                            self.mmu
                                .fast_page_read(space, dst_pfn)
                                .is_none_or(|dst_ro| core::ptr::eq(src_page, dst_ro))
                        } else {
                            false
                        };
                        if may_alias {
                            break;
                        }
                    }
                    scratch[..bytes].copy_from_slice(&src_page.data[src_start..src_start + bytes]);
                    let Some(dst_page) = self.mmu.fast_page_write(space, dst_pfn) else {
                        break;
                    };
                    dst_page.data[dst_start..dst_start + bytes].copy_from_slice(&scratch[..bytes]);
                }
            }
            let n_u64 = n as u64;
            let advance = n_u64.wrapping_mul(elem_u64);
            rcx -= n_u64;
            if backward {
                rdi = rdi.wrapping_sub(advance);
                if matches!(kind, RepKind::Movs(_)) {
                    rsi = rsi.wrapping_sub(advance);
                }
            } else {
                rdi = rdi.wrapping_add(advance);
                if matches!(kind, RepKind::Movs(_)) {
                    rsi = rsi.wrapping_add(advance);
                }
            }
            done += n_u64;
        }

        if done == 0 {
            return RepFastResult::NotApplicable;
        }
        write_u64_reg(self, regs.rcx, rcx);
        write_u64_reg(self, regs.rdi, rdi);
        if matches!(kind, RepKind::Movs(_)) {
            write_u64_reg(self, regs.rsi, rsi);
        }
        self.cpu.reg_file.clear_unique();
        if rcx == 0 && budget > done {
            // Match exact P-Code loop: `done` loop iterations + 1 exit check iteration.
            let total = done + 1;
            self.cpu.icount = self.cpu.icount.saturating_add(total);
            self.cpu.pc = inst_next;
            self.cpu.context = decoded.next_context;
            self.cpu.sync_pc_to_reg();
            return RepFastResult::Done(StepOutcome::Continue(total));
        }
        self.cpu.icount = self.cpu.icount.saturating_add(done);
        if done == budget {
            self.cpu.pc = addr;
            self.cpu.sync_pc_to_reg();
            return RepFastResult::Done(StepOutcome::Stop(done, EmuExit::StepLimit));
        }
        RepFastResult::Partial(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::PagePerm;
    use gndli_core::{AddressSpaceId, AddressSpaceKind, Endianness};
    use gndli_sleigh::{
        Decoder, IsaInfo, PcodeInst, RegisterDef, RegisterMap, SleighError, SpaceDef,
    };

    const RAM: AddressSpaceId = AddressSpaceId(0);
    const CONST: AddressSpaceId = AddressSpaceId(1);
    const REG: AddressSpaceId = AddressSpaceId(2);
    const UNIQ: AddressSpaceId = AddressSpaceId(3);

    fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
        Varnode {
            space,
            offset,
            size,
        }
    }

    fn op(
        opcode: PcodeOp,
        out: Option<Varnode>,
        inputs: Vec<Varnode>,
        ts: Option<AddressSpaceId>,
    ) -> PcodeInst {
        PcodeInst {
            op: opcode,
            output: out,
            inputs,
            target_space: ts,
            user_op: None,
        }
    }

    struct RepDecoder(IsaInfo);

    impl Decoder for RepDecoder {
        fn isa_info(&self) -> &IsaInfo {
            &self.0
        }

        fn spec_digest(&self) -> [u8; 32] {
            [0u8; 32]
        }

        fn decode(
            &self,
            addr: Address,
            _bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let rcx = vn(REG, 8, 8);
            let rdi = vn(REG, 56, 8);
            let rax = vn(REG, 0, 8);
            let df = vn(REG, 522, 1);
            let ops = vec![
                op(
                    PcodeOp::IntEqual,
                    Some(vn(UNIQ, 0, 1)),
                    vec![rcx, vn(CONST, 0, 8)],
                    None,
                ),
                op(
                    PcodeOp::CBranch,
                    None,
                    vec![vn(RAM, addr.offset + 2, 8), vn(UNIQ, 0, 1)],
                    None,
                ),
                op(PcodeOp::IntSub, Some(rcx), vec![rcx, vn(CONST, 1, 8)], None),
                op(PcodeOp::Copy, Some(vn(UNIQ, 8, 8)), vec![rdi], None),
                op(
                    PcodeOp::IntAdd,
                    Some(vn(UNIQ, 16, 8)),
                    vec![rdi, vn(CONST, 1, 8)],
                    None,
                ),
                op(PcodeOp::IntZExt, Some(vn(UNIQ, 24, 8)), vec![df], None),
                op(
                    PcodeOp::IntMult,
                    Some(vn(UNIQ, 32, 8)),
                    vec![vn(CONST, 2, 8), vn(UNIQ, 24, 8)],
                    None,
                ),
                op(
                    PcodeOp::IntSub,
                    Some(rdi),
                    vec![vn(UNIQ, 16, 8), vn(UNIQ, 32, 8)],
                    None,
                ),
                op(
                    PcodeOp::Copy,
                    Some(vn(UNIQ, 40, 1)),
                    vec![vn(REG, rax.offset, 1)],
                    None,
                ),
                op(
                    PcodeOp::Store,
                    None,
                    vec![vn(CONST, 0, 8), vn(UNIQ, 8, 8), vn(UNIQ, 40, 1)],
                    Some(RAM),
                ),
                op(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, 8)], None),
            ];
            Ok(DecodedInst {
                addr,
                len: 2,
                mnemonic: "STOSB.REP".to_string(),
                operands_text: "RDI".to_string(),
                ops,
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            })
        }
    }

    fn make_emu() -> Emulator {
        let info = IsaInfo {
            language_id: "x86:LE:64:default".to_string(),
            arch: ArchId::X86_64,
            endian: Endianness::Little,
            addr_bits: 64,
            spaces: vec![SpaceDef {
                id: RAM,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            }],
            default_space: RAM,
            const_space: CONST,
            register_space: REG,
            unique_space: UNIQ,
            registers: RegisterMap::new(
                REG,
                vec![
                    RegisterDef {
                        name: "RAX".to_string(),
                        offset: 0,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RCX".to_string(),
                        offset: 8,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RSI".to_string(),
                        offset: 48,
                        size: 8,
                    },
                    RegisterDef {
                        name: "RDI".to_string(),
                        offset: 56,
                        size: 8,
                    },
                    RegisterDef {
                        name: "DF".to_string(),
                        offset: 522,
                        size: 1,
                    },
                ],
            ),
            program_counter: None,
            stack_pointer: None,
            context_fields: Vec::new(),
            default_context: ContextState::default(),
            noflow_mask: ContextState::default(),
            user_ops: Vec::new(),
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        };
        let mut emu = Emulator::new(Arc::new(RepDecoder(info)), Default::default());
        emu.mmu_mut()
            .map_range(
                Address::new(RAM, 0x1000),
                0x3000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .expect("map");
        emu.mmu_mut()
            .write_bytes_raw(Address::new(RAM, 0x1000), &[0xf3, 0xaa], true)
            .expect("code");
        emu.set_pc(Address::new(RAM, 0x1000));
        emu.set_reg("RAX", 0x5a).expect("rax");
        emu.set_reg("RDI", 0x2000).expect("rdi");
        emu
    }

    #[test]
    fn fast_rep_stosb_matches_single_step_icount_and_regs() {
        let mut fast = make_emu();
        let mut slow = make_emu();
        fast.set_reg("RCX", 5000).expect("rcx");
        slow.set_reg("RCX", 5000).expect("rcx");
        // Exact budget == RCX stops at addr after 5000 iterations (before RCX==0 exit check).
        assert_eq!(fast.step_insn_with_budget(5000), EmuExit::StepLimit);
        for _ in 0..5000 {
            assert_eq!(slow.step_insn(), EmuExit::StepLimit);
        }
        assert_eq!(fast.pc(), slow.pc());
        assert_eq!(fast.icount(), slow.icount());
        assert_eq!(
            fast.get_reg("RCX").expect("rcx"),
            slow.get_reg("RCX").expect("rcx")
        );
        assert_eq!(
            fast.get_reg("RDI").expect("rdi"),
            slow.get_reg("RDI").expect("rdi")
        );

        // Final step completes exit check and advances PC to 0x1002.
        assert_eq!(fast.step_insn_with_budget(10), EmuExit::StepLimit);
        assert_eq!(slow.step_insn(), EmuExit::StepLimit);
        assert_eq!(fast.pc().offset, 0x1002);
        assert_eq!(fast.icount(), 5001);
        assert_eq!(fast.icount(), slow.icount());
        let mut buf_f = vec![0u8; 5000];
        let mut buf_s = vec![0u8; 5000];
        fast.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut buf_f)
            .expect("rf");
        slow.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut buf_s)
            .expect("rs");
        assert_eq!(buf_f, buf_s);
        assert!(buf_f.iter().all(|&b| b == 0x5a));
    }

    struct MovsbDecoder(IsaInfo);

    impl Decoder for MovsbDecoder {
        fn isa_info(&self) -> &IsaInfo {
            &self.0
        }

        fn spec_digest(&self) -> [u8; 32] {
            [1u8; 32]
        }

        fn decode(
            &self,
            addr: Address,
            _bytes: &[u8],
            ctx: ContextState,
        ) -> Result<DecodedInst, SleighError> {
            let rcx = vn(REG, 8, 8);
            let rdi = vn(REG, 56, 8);
            let rsi = vn(REG, 48, 8);
            let df = vn(REG, 522, 1);
            let ops = vec![
                op(
                    PcodeOp::IntEqual,
                    Some(vn(UNIQ, 0, 1)),
                    vec![rcx, vn(CONST, 0, 8)],
                    None,
                ),
                op(
                    PcodeOp::CBranch,
                    None,
                    vec![vn(RAM, addr.offset + 2, 8), vn(UNIQ, 0, 1)],
                    None,
                ),
                op(PcodeOp::IntSub, Some(rcx), vec![rcx, vn(CONST, 1, 8)], None),
                op(PcodeOp::Copy, Some(vn(UNIQ, 8, 8)), vec![rdi], None),
                op(
                    PcodeOp::IntAdd,
                    Some(vn(UNIQ, 16, 8)),
                    vec![rdi, vn(CONST, 1, 8)],
                    None,
                ),
                op(PcodeOp::IntZExt, Some(vn(UNIQ, 24, 8)), vec![df], None),
                op(
                    PcodeOp::IntMult,
                    Some(vn(UNIQ, 32, 8)),
                    vec![vn(CONST, 2, 8), vn(UNIQ, 24, 8)],
                    None,
                ),
                op(
                    PcodeOp::IntSub,
                    Some(rdi),
                    vec![vn(UNIQ, 16, 8), vn(UNIQ, 32, 8)],
                    None,
                ),
                op(PcodeOp::Copy, Some(vn(UNIQ, 40, 8)), vec![rsi], None),
                op(
                    PcodeOp::IntAdd,
                    Some(vn(UNIQ, 48, 8)),
                    vec![rsi, vn(CONST, 1, 8)],
                    None,
                ),
                op(PcodeOp::IntZExt, Some(vn(UNIQ, 56, 8)), vec![df], None),
                op(
                    PcodeOp::IntMult,
                    Some(vn(UNIQ, 64, 8)),
                    vec![vn(CONST, 2, 8), vn(UNIQ, 56, 8)],
                    None,
                ),
                op(
                    PcodeOp::IntSub,
                    Some(rsi),
                    vec![vn(UNIQ, 48, 8), vn(UNIQ, 64, 8)],
                    None,
                ),
                op(
                    PcodeOp::Load,
                    Some(vn(UNIQ, 72, 1)),
                    vec![vn(CONST, 0, 8), vn(UNIQ, 40, 8)],
                    Some(RAM),
                ),
                op(
                    PcodeOp::Copy,
                    Some(vn(UNIQ, 80, 1)),
                    vec![vn(UNIQ, 72, 1)],
                    None,
                ),
                op(
                    PcodeOp::Store,
                    None,
                    vec![vn(CONST, 0, 8), vn(UNIQ, 8, 8), vn(UNIQ, 80, 1)],
                    Some(RAM),
                ),
                op(PcodeOp::Branch, None, vec![vn(RAM, addr.offset, 8)], None),
            ];
            Ok(DecodedInst {
                addr,
                len: 2,
                mnemonic: "MOVSB.REP".to_string(),
                operands_text: "RDI,RSI".to_string(),
                ops,
                delay_slot_bytes: 0,
                next_context: ctx,
                context_commits: Vec::new(),
            })
        }
    }

    struct AliasTranslator;

    impl crate::mem::VaTranslator for AliasTranslator {
        fn is_enabled(&self) -> bool {
            true
        }

        fn translate(
            &self,
            _space: AddressSpaceId,
            vaddr: u64,
            _access: crate::mem::VaAccess,
            _phys_read: crate::mem::PhysReadCallback<'_>,
            _phys_write: crate::mem::PhysWriteCallback<'_>,
        ) -> Result<crate::mem::VaTranslation, crate::error::MemFaultKind> {
            // Alias VA page 0x3000 onto physical page 0x2000; identity-map all others.
            let paddr = if (vaddr >> PAGE_SHIFT) == 3 {
                0x2000 | (vaddr & PAGE_MASK)
            } else {
                vaddr
            };
            Ok(crate::mem::VaTranslation {
                paddr,
                page_size: PAGE_SIZE as u64,
                writable: true,
                executable: true,
            })
        }
    }

    #[test]
    fn fast_rep_movsb_preserves_forward_overlap_replication_across_va_alias() {
        let info = make_emu().isa_info().clone();
        let build = || {
            let mut emu = Emulator::new(Arc::new(MovsbDecoder(info.clone())), Default::default());
            emu.mmu_mut()
                .map_range(
                    Address::new(RAM, 0x1000),
                    0x2000,
                    PagePerm::RWX | PagePerm::INIT,
                )
                .expect("map");
            emu.mmu_mut()
                .write_bytes_raw(Address::new(RAM, 0x1000), &[0xf3, 0xa4], true)
                .expect("code");
            let mut seed = [0u8; 16];
            seed[0] = 0xab;
            emu.mmu_mut()
                .write_bytes_raw(Address::new(RAM, 0x2000), &seed, true)
                .expect("seed");
            emu.mmu_mut()
                .set_translator(Some(Arc::new(AliasTranslator)));
            emu.set_pc(Address::new(RAM, 0x1000));
            emu.set_reg("RSI", 0x2000).expect("rsi");
            emu.set_reg("RDI", 0x3001).expect("rdi");
            emu.set_reg("RCX", 8).expect("rcx");
            emu
        };
        let mut fast = build();
        let mut slow = build();
        assert_eq!(fast.step_insn_with_budget(64), EmuExit::StepLimit);
        for _ in 0..9 {
            assert_eq!(slow.step_insn(), EmuExit::StepLimit);
        }
        let mut out_f = [0u8; 9];
        let mut out_s = [0u8; 9];
        fast.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut out_f)
            .expect("rf");
        slow.mmu_mut()
            .read_bytes(Address::new(RAM, 0x2000), &mut out_s)
            .expect("rs");
        assert_eq!(out_f, [0xab; 9]);
        assert_eq!(out_f, out_s);
        assert_eq!(fast.pc().offset, 0x1002);
        assert_eq!(fast.icount(), slow.icount());
    }
}
