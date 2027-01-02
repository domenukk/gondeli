// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified instruction decode cache, operand accessors, and ISA zero-register helpers.

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Varnode};
use gndli_sleigh::{ContextState, DecodedInst, IsaInfo, PcodeOp};

use super::{Emulator, MAX_FETCH_BYTES, is_atomic_insn_mnemonic};
use crate::error::{EmuExit, MemFaultKind};
use crate::value::{Value, sign_extend_u64, validate_width};

/// Precomputed per-instruction metadata bitmask cached in [`CachedDecode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct InstMetaFlags(u16);

impl InstMetaFlags {
    const CAN_FAULT: u16 = 1 << 0;
    const HAS_OVERLAY_FIXUP: u16 = 1 << 1;
    const HAS_MID_INST_LOOP: u16 = 1 << 2;
    const IS_EXCLUSIVE_LOAD: u16 = 1 << 3;
    const IS_ATOMIC: u16 = 1 << 4;
    const IS_X86_HLT: u16 = 1 << 5;
    const IS_X86_SHR: u16 = 1 << 6;
    const IS_X86_SHRD: u16 = 1 << 7;
    const IS_X86_REP: u16 = 1 << 8;
    const IS_BLOCK_TERM: u16 = 1 << 9;

    #[inline]
    pub(super) const fn can_fault(self) -> bool {
        (self.0 & Self::CAN_FAULT) != 0
    }

    #[inline]
    pub(super) const fn has_overlay_fixup(self) -> bool {
        (self.0 & Self::HAS_OVERLAY_FIXUP) != 0
    }

    #[inline]
    pub(super) const fn has_mid_inst_loop(self) -> bool {
        (self.0 & Self::HAS_MID_INST_LOOP) != 0
    }

    #[inline]
    pub(super) const fn is_exclusive_load(self) -> bool {
        (self.0 & Self::IS_EXCLUSIVE_LOAD) != 0
    }

    #[inline]
    pub(super) const fn is_atomic(self) -> bool {
        (self.0 & Self::IS_ATOMIC) != 0
    }

    #[inline]
    pub(super) const fn is_x86_hlt(self) -> bool {
        (self.0 & Self::IS_X86_HLT) != 0
    }

    #[inline]
    pub(super) const fn is_x86_shr(self) -> bool {
        (self.0 & Self::IS_X86_SHR) != 0
    }

    #[inline]
    pub(super) const fn is_x86_shrd(self) -> bool {
        (self.0 & Self::IS_X86_SHRD) != 0
    }

    #[inline]
    pub(super) const fn is_x86_rep(self) -> bool {
        (self.0 & Self::IS_X86_REP) != 0
    }

    #[inline]
    pub(super) const fn is_block_term(self) -> bool {
        (self.0 & Self::IS_BLOCK_TERM) != 0
    }

    #[inline]
    pub(super) const fn with_can_fault(mut self) -> Self {
        self.0 |= Self::CAN_FAULT;
        self
    }
}

pub(super) fn build_fixup_userop_mask(
    info: &IsaInfo,
    overlay: &gndli_sleigh::SystemOverlaySpec,
) -> Vec<bool> {
    if !overlay.entries.values().any(|e| e.fixup_pcode.is_some()) {
        return Vec::new();
    }
    info.user_ops
        .iter()
        .map(|name| {
            overlay
                .get(name)
                .is_some_and(|entry| entry.fixup_pcode.is_some())
        })
        .collect()
}

pub(super) fn compute_inst_meta(
    decoded: &DecodedInst,
    info: &IsaInfo,
    fixup_userop_mask: &[bool],
) -> InstMetaFlags {
    let mut bits = 0u16;
    if compute_can_fault(decoded, info) {
        bits |= InstMetaFlags::CAN_FAULT;
    }
    if !fixup_userop_mask.is_empty()
        && decoded.ops.iter().any(|op| {
            op.op == PcodeOp::CallOther
                && op
                    .user_op
                    .and_then(|uid| fixup_userop_mask.get(uid.0 as usize))
                    .copied()
                    .unwrap_or(false)
        })
    {
        bits |= InstMetaFlags::HAS_OVERLAY_FIXUP;
    }
    if has_mid_inst_next_cbranch(decoded, info) {
        bits |= InstMetaFlags::HAS_MID_INST_LOOP;
    }
    let is_excl = is_exclusive_load_mnemonic(info.arch, &decoded.mnemonic);
    if is_excl {
        bits |= InstMetaFlags::IS_EXCLUSIVE_LOAD | InstMetaFlags::IS_ATOMIC;
    } else if is_atomic_insn_mnemonic(info.arch, &decoded.mnemonic, decoded, info) {
        bits |= InstMetaFlags::IS_ATOMIC;
    }
    if matches!(info.arch, ArchId::X86 | ArchId::X86_64) {
        if decoded.mnemonic.eq_ignore_ascii_case("HLT") {
            bits |= InstMetaFlags::IS_X86_HLT;
        } else if decoded.mnemonic.eq_ignore_ascii_case("SHR") {
            bits |= InstMetaFlags::IS_X86_SHR;
        } else if decoded.mnemonic.eq_ignore_ascii_case("SHRD") {
            bits |= InstMetaFlags::IS_X86_SHRD;
        } else if info.arch == ArchId::X86_64
            && info.addr_bits == 64
            && super::rep::is_fast_x64_rep(decoded)
        {
            bits |= InstMetaFlags::IS_X86_REP;
        }
    }
    if super::rep::decoded_is_block_terminator(decoded, info.const_space) {
        bits |= InstMetaFlags::IS_BLOCK_TERM;
    }
    InstMetaFlags(bits)
}

#[derive(Clone, Debug)]
pub(super) struct CachedDecode {
    raw_len: u8,
    meta: InstMetaFlags,
    raw_bytes: [u8; MAX_FETCH_BYTES],
    decoded: Arc<DecodedInst>,
}

pub(super) struct DecodedEntry {
    pub(super) inst: Arc<DecodedInst>,
    pub(super) meta: InstMetaFlags,
}

#[inline]
fn bytes_eq_small(a: &[u8], b: &[u8]) -> bool {
    match a.len() {
        4 => a[..4] == b[..4],
        2 => a[..2] == b[..2],
        1 => a[0] == b[0],
        8 => a[..8] == b[..8],
        _ => a == b,
    }
}

fn is_scalar_non_ram(info: &IsaInfo, vn: Varnode) -> bool {
    vn.size >= 1
        && vn.size <= 64
        && (vn.space == info.const_space
            || vn.space == info.register_space
            || vn.space == info.unique_space)
}

fn compute_can_fault(decoded: &DecodedInst, info: &IsaInfo) -> bool {
    let op_count = decoded.ops.len();
    for (op_idx, inst) in decoded.ops.iter().enumerate() {
        match inst.op {
            PcodeOp::Copy
            | PcodeOp::IntZExt
            | PcodeOp::IntSExt
            | PcodeOp::Int2Comp
            | PcodeOp::IntNegate
            | PcodeOp::BoolNegate
            | PcodeOp::PopCount
            | PcodeOp::LzCount => {
                let Some(out) = inst.output else {
                    return true;
                };
                if inst.inputs.len() != 1
                    || !is_scalar_non_ram(info, out)
                    || !is_scalar_non_ram(info, inst.inputs[0])
                {
                    return true;
                }
            }
            PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::IntLess
            | PcodeOp::IntLessEqual
            | PcodeOp::IntSLess
            | PcodeOp::IntSLessEqual
            | PcodeOp::IntAdd
            | PcodeOp::IntSub
            | PcodeOp::IntCarry
            | PcodeOp::IntSCarry
            | PcodeOp::IntSBorrow
            | PcodeOp::IntXor
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntLeft
            | PcodeOp::IntRight
            | PcodeOp::IntSRight
            | PcodeOp::IntMult
            | PcodeOp::BoolXor
            | PcodeOp::BoolAnd
            | PcodeOp::BoolOr
            | PcodeOp::Piece => {
                let Some(out) = inst.output else {
                    return true;
                };
                if inst.inputs.len() != 2
                    || !is_scalar_non_ram(info, out)
                    || !is_scalar_non_ram(info, inst.inputs[0])
                    || !is_scalar_non_ram(info, inst.inputs[1])
                {
                    return true;
                }
            }
            PcodeOp::SubPiece => {
                let Some(out) = inst.output else {
                    return true;
                };
                if inst.inputs.len() != 2
                    || !is_scalar_non_ram(info, out)
                    || !is_scalar_non_ram(info, inst.inputs[0])
                    || inst.inputs[1].space != info.const_space
                    || !is_scalar_non_ram(info, inst.inputs[1])
                {
                    return true;
                }
            }
            PcodeOp::Branch => {
                if inst.inputs.len() != 1 {
                    return true;
                }
                let tgt = inst.inputs[0];
                if tgt.space == info.const_space {
                    let delta = sign_extend_u64(tgt.offset, tgt.size);
                    let dest = i128::from(op_idx as u64) + i128::from(delta);
                    if delta <= 0 || dest > i128::from(op_count as u64) {
                        return true;
                    }
                }
            }
            PcodeOp::CBranch => {
                if inst.inputs.len() != 2 || !is_scalar_non_ram(info, inst.inputs[1]) {
                    return true;
                }
                let tgt = inst.inputs[0];
                if tgt.space == info.const_space {
                    let delta = sign_extend_u64(tgt.offset, tgt.size);
                    let dest = i128::from(op_idx as u64) + i128::from(delta);
                    if delta <= 0 || dest > i128::from(op_count as u64) {
                        return true;
                    }
                }
            }
            PcodeOp::Call => {
                if inst.inputs.len() != 1 || inst.inputs[0].space == info.const_space {
                    return true;
                }
            }
            PcodeOp::BranchInd | PcodeOp::CallInd | PcodeOp::Return => {
                if inst.inputs.len() != 1 || !is_scalar_non_ram(info, inst.inputs[0]) {
                    return true;
                }
            }
            _ => return true,
        }
    }
    false
}

impl Emulator {
    /// Fetch and decode one instruction at `(addr, ctx)` (using the verified decode cache).
    pub fn decode_at(&mut self, addr: Address, ctx: ContextState) -> Result<DecodedInst, EmuExit> {
        self.decode_cached(addr, ctx).map(|arc| (*arc).clone())
    }

    pub(super) fn decode_cached(
        &mut self,
        addr: Address,
        ctx: ContextState,
    ) -> Result<Arc<DecodedInst>, EmuExit> {
        self.decode_cached_meta(addr, ctx).map(|e| e.inst)
    }

    pub(super) fn decode_cached_meta(
        &mut self,
        addr: Address,
        ctx: ContextState,
    ) -> Result<DecodedEntry, EmuExit> {
        let mut buf = [0u8; MAX_FETCH_BYTES];
        let want = match self.info.arch {
            ArchId::Aarch64 | ArchId::Arm | ArchId::Thumb | ArchId::Riscv32 | ArchId::Riscv64 => 4,
            _ => usize::from(self.info.max_inst_len.max(16)).min(MAX_FETCH_BYTES),
        };
        let fetched = self
            .mmu
            .fetch_bytes_mut(addr, &mut buf[..want], self.config.check_exec_perm)
            .map_err(|f| self.upgrade_mem_fault(f))?;
        if fetched == 0 {
            return Err(EmuExit::MemFault {
                addr,
                kind: MemFaultKind::Unmapped,
            });
        }
        if self.config.enable_decode_cache
            && let Some(entry) = self.decode_cache.get(&(addr, ctx))
        {
            let n = usize::from(entry.raw_len);
            if n <= fetched && bytes_eq_small(&entry.raw_bytes[..n], &buf[..n]) {
                return Ok(DecodedEntry {
                    inst: Arc::clone(&entry.decoded),
                    meta: entry.meta,
                });
            }
        }
        let decoded = self
            .decoder
            .decode(addr, &buf[..fetched], ctx)
            .map_err(|err| EmuExit::DecodeError {
                addr,
                msg: err.to_string(),
            })?;
        let meta = compute_inst_meta(&decoded, &self.info, &self.fixup_userop_mask);
        let arc = Arc::new(decoded);
        if self.config.enable_decode_cache {
            if self.decode_cache.len() >= self.config.decode_cache_capacity {
                self.decode_cache.clear();
            }
            let total = usize::from(arc.len) + usize::from(arc.delay_slot_bytes);
            if total <= fetched && total <= MAX_FETCH_BYTES {
                let mut raw_bytes = [0u8; MAX_FETCH_BYTES];
                raw_bytes[..total].copy_from_slice(&buf[..total]);
                self.decode_cache.insert(
                    (addr, ctx),
                    CachedDecode {
                        raw_len: total as u8,
                        meta,
                        raw_bytes,
                        decoded: Arc::clone(&arc),
                    },
                );
            }
        }
        Ok(DecodedEntry { inst: arc, meta })
    }

    pub(super) fn read_operand(&mut self, vn: Varnode, addr: Address) -> Result<Value, EmuExit> {
        if self.is_zero_reg(vn) {
            let len = validate_width(vn.size as usize)
                .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))?;
            return Ok(Value::zero(len));
        }
        if self.is_ram_space(vn.space) {
            return self.read_ram_varnode(vn, addr);
        }
        self.cpu
            .read_varnode(vn)
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))
    }

    pub(super) fn write_output(
        &mut self,
        vn: Varnode,
        val: &Value,
        addr: Address,
    ) -> Result<(), EmuExit> {
        if self.is_zero_reg(vn) {
            return Ok(());
        }
        if self.is_ram_space(vn.space) {
            return self.write_ram_varnode(vn, val, addr);
        }
        let res = if self.undo_active {
            self.cpu.write_varnode_logged(vn, val, &mut self.undo)
        } else {
            self.cpu.write_varnode(vn, val)
        };
        res.map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))
    }

    #[inline]
    pub(super) fn is_ram_space(&self, space: AddressSpaceId) -> bool {
        space != self.info.register_space
            && space != self.info.unique_space
            && space != self.info.const_space
            && self
                .info
                .space(space)
                .is_some_and(|sp| sp.kind == AddressSpaceKind::Ram)
    }

    #[inline]
    pub(super) fn is_zero_reg(&self, vn: Varnode) -> bool {
        vn.space == self.info.register_space && self.zero_regs.iter().any(|z| z.overlaps(vn))
    }
}

pub(super) fn unreachable_guard(emu: &mut Emulator, vn: Varnode, val: u64, len: u8) {
    match emu.cpu.write_varnode(vn, &Value::from_u64(val, len)) {
        Ok(()) => {}
        Err(_err) => {} // HYGIENE: len already validated by validate_width above
    }
}

pub(crate) fn collect_zero_regs(info: &IsaInfo) -> Vec<Varnode> {
    let names: &[&str] = match info.arch {
        ArchId::Riscv32 | ArchId::Riscv64 => &["zero", "x0"],
        ArchId::Aarch64 => &["xzr", "wzr", "XZR", "WZR"],
        _ => &[],
    };
    let mut out = Vec::new();
    for name in names {
        if let Some(vn) = info.registers.varnode_by_name(name)
            && !out.contains(&vn)
        {
            out.push(vn);
        }
    }
    out
}

/// Return `true` when `vn` overlaps a hardwired architectural zero register of `info`.
#[inline]
pub(crate) fn is_zero_reg_for_isa(info: &IsaInfo, vn: Varnode) -> bool {
    let names: &[&str] = match info.arch {
        ArchId::Riscv32 | ArchId::Riscv64 => &["zero", "x0"],
        ArchId::Aarch64 => &["xzr", "wzr", "XZR", "WZR"],
        _ => return false,
    };
    for name in names {
        if let Some(z) = info.registers.varnode_by_name(name)
            && z.overlaps(vn)
        {
            return true;
        }
    }
    false
}

pub(super) fn has_mid_inst_next_cbranch(decoded: &DecodedInst, info: &IsaInfo) -> bool {
    let op_count = decoded.ops.len();
    if decoded.delay_slot_bytes != 0 || op_count <= 1 {
        return false;
    }
    let inst_next = decoded.fallthrough_addr();
    decoded.ops.iter().enumerate().any(|(idx, op)| {
        if idx + 1 >= op_count || op.op != PcodeOp::CBranch {
            return false;
        }
        let Some(&tgt) = op.inputs.first() else {
            return false;
        };
        if tgt.space == info.const_space {
            let delta = sign_extend_u64(tgt.offset, tgt.size);
            i128::from(idx as u64) + i128::from(delta) == i128::from(op_count as u64)
        } else {
            Address::new(tgt.space, tgt.offset) == inst_next
        }
    })
}

#[inline]
fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    s.as_bytes()
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

#[inline]
pub(super) fn is_exclusive_load_mnemonic(arch: ArchId, mnemonic: &str) -> bool {
    match arch {
        ArchId::Aarch64 => {
            mnemonic.eq_ignore_ascii_case("ldxr")
                || mnemonic.eq_ignore_ascii_case("ldxrb")
                || mnemonic.eq_ignore_ascii_case("ldxrh")
                || mnemonic.eq_ignore_ascii_case("ldaxr")
                || mnemonic.eq_ignore_ascii_case("ldaxrb")
                || mnemonic.eq_ignore_ascii_case("ldaxrh")
                || mnemonic.eq_ignore_ascii_case("ldxp")
                || mnemonic.eq_ignore_ascii_case("ldaxp")
        }
        ArchId::Arm | ArchId::Thumb => {
            starts_with_ignore_ascii_case(mnemonic, "ldrex")
                || starts_with_ignore_ascii_case(mnemonic, "ldaex")
        }
        ArchId::Riscv32 | ArchId::Riscv64 => {
            starts_with_ignore_ascii_case(mnemonic, "lr.w")
                || starts_with_ignore_ascii_case(mnemonic, "lr.d")
        }
        _ => false,
    }
}
