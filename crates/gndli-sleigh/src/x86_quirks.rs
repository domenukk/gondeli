//! Clean-room `x86` / `x86_64` post-decode architectural quirk fixes for upstream Ghidra SLEIGH
//! specs (`ia.sinc`):
//! - Reject legacy 1-byte opcodes that are unconditionally `#UD` in 64-bit long mode where
//!   `ia.sinc` checks `bit64=0` (bit 4 of `addrsize`, cleared by prefix `0x67`) or omits
//!   `longMode=0` (`JMPF`/`CALLF` direct `ptr16:16`/`ptr16:32`).
//! - Re-decode register-direct `0x67 0x63 <modrm>` (`MOVSXD r32, r32`, `mod == 3`, no `0x66` /
//!   `REX.W`) where `ia.sinc:4203` checks `bit64=1` instead of `longMode=1`.
//! - Patch `:BSF`/`:BSR` (`ia.sinc:2617-2832`, 16/32/64-bit, reg or mem) so `src == 0` (`ZF == 1`)
//!   skips the trailing destination assignment and 32-bit `check_Reg32_dest` zero-extension,
//!   leaving the full destination register unchanged per Intel/AMD silicon and QEMU TCG (while
//!   leaving `TZCNT` `F3 0F BC` and `LZCNT` `F3 0F BD` untouched).

use gndli_core::Address;

use crate::backend::{RawDecoded, SleighBackend};
use crate::context::ContextState;
use crate::error::SleighError;
use crate::isa::IsaInfo;
use crate::model::{PcodeInst, PcodeOp};

fn scan_x64_prefixes(slice: &[u8]) -> (usize, bool, bool, bool) {
    let mut i = 0usize;
    let mut has_66 = false;
    let mut has_67 = false;
    while i < slice.len() {
        match slice[i] {
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0xf0 | 0xf2 | 0xf3 => i += 1,
            0x66 => {
                has_66 = true;
                i += 1;
            }
            0x67 => {
                has_67 = true;
                i += 1;
            }
            _ => break,
        }
    }
    let mut has_rex_w = false;
    while i < slice.len() && (0x40..=0x4f).contains(&slice[i]) {
        has_rex_w = (slice[i] & 0x08) != 0;
        i += 1;
    }
    (i, has_66, has_67, has_rex_w)
}

/// Returns `true` if `slice` encodes a legacy 1-byte opcode that is unconditionally `#UD` in
/// x86-64 64-bit mode and mis-accepted by upstream Ghidra `ia.sinc`.
pub(crate) fn x64_is_invalid_legacy_opcode(slice: &[u8]) -> bool {
    let (mut i, _, _, _) = scan_x64_prefixes(slice);
    while i < slice.len() {
        match slice[i] {
            0x26 | 0x2e | 0x36 | 0x3e | 0x40..=0x4f | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3 => i += 1,
            _ => break,
        }
    }
    matches!(
        slice.get(i).copied(),
        Some(0x27 | 0x2f | 0x37 | 0x3f | 0x9a | 0xce | 0xd4 | 0xd5 | 0xd6 | 0xea)
    )
}

/// Re-decodes register-direct `0x67 0x63 <modrm>` (`MOVSXD r32, r32`) with `0x67` elided and
/// restores the original prefix byte count.
pub(crate) fn decode_x64_movsxd_with_addrsize(
    backend: &dyn SleighBackend,
    addr: Address,
    slice: &[u8],
    ctx: ContextState,
) -> Result<Option<RawDecoded>, SleighError> {
    let (opc_idx, has_66, has_67, has_rex_w) = scan_x64_prefixes(slice);
    if !has_67 || has_66 || has_rex_w || slice.get(opc_idx) != Some(&0x63) {
        return Ok(None);
    }
    let Some(&modrm) = slice.get(opc_idx + 1) else {
        return Ok(None);
    };
    if (modrm >> 6) != 3 {
        return Ok(None);
    }
    let mut stripped = Vec::with_capacity(slice.len());
    let mut removed = 0u8;
    for &b in &slice[..opc_idx] {
        if b == 0x67 {
            removed = removed.saturating_add(1);
        } else {
            stripped.push(b);
        }
    }
    stripped.extend_from_slice(&slice[opc_idx..]);
    let mut raw = match backend.decode_raw(addr, &stripped, ctx) {
        Ok(r) => r,
        Err(SleighError::NoMatch { .. }) => return Ok(None),
        Err(err) => return Err(err),
    };
    let total = usize::from(raw.len).saturating_add(usize::from(removed));
    if total > slice.len() || total > 15 || raw.delay_slot_bytes != 0 {
        return Ok(None);
    }
    if raw.ops.iter().any(|o| {
        matches!(
            o.op,
            PcodeOp::Branch | PcodeOp::CBranch | PcodeOp::Call | PcodeOp::CallInd
        )
    }) {
        return Ok(None);
    }
    raw.len = total as u8;
    Ok(Some(raw))
}

/// Redirects `:BSF`/`:BSR`'s initial `if (ZF == 1) goto <done>` branch past the trailing
/// destination write so `src == 0` preserves the entire destination register (untouched for `F3`
/// `TZCNT`/`LZCNT`).
pub(crate) fn patch_x86_bsf_bsr_zero_dest(
    ops: &mut [PcodeInst],
    info: &IsaInfo,
    slice: &[u8],
    allow_rex: bool,
) {
    let mut i = 0usize;
    let mut has_f3 = false;
    while i < slice.len() {
        match slice[i] {
            0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 => i += 1,
            0x40..=0x4f if allow_rex => i += 1,
            0xf3 => {
                has_f3 = true;
                i += 1;
            }
            _ => break,
        }
    }
    if has_f3 || slice.get(i) != Some(&0x0f) || !matches!(slice.get(i + 1), Some(0xbc | 0xbd)) {
        return;
    }
    let op_count = ops.len();
    let Some(zf_vn) = info.registers.varnode_by_name("ZF") else {
        return;
    };
    let has_back_branch = ops.iter().enumerate().any(|(idx, inst)| {
        inst.op == PcodeOp::Branch
            && inst.inputs.first().is_some_and(|t| {
                t.space == info.const_space
                    && (i128::from(idx as u64) + i128::from(sext_off(t.offset, t.size)))
                        < i128::from(idx as u64)
            })
    });
    if !has_back_branch {
        return;
    }
    let mut zf_written = false;
    for idx in 0..op_count {
        if ops[idx].output == Some(zf_vn) {
            zf_written = true;
            continue;
        }
        if zf_written && ops[idx].op == PcodeOp::CBranch {
            let is_const_one =
                |vn: gndli_core::Varnode| vn.space == info.const_space && vn.offset == 1;
            let is_zf_cond = ops[idx].inputs.get(1) == Some(&zf_vn)
                || (idx > 0
                    && ops[idx - 1].op == PcodeOp::IntEqual
                    && ops[idx - 1].output == ops[idx].inputs.get(1).copied()
                    && ops[idx - 1].inputs.len() == 2
                    && ((ops[idx - 1].inputs[0] == zf_vn && is_const_one(ops[idx - 1].inputs[1]))
                        || (ops[idx - 1].inputs[1] == zf_vn
                            && is_const_one(ops[idx - 1].inputs[0]))));
            if is_zf_cond
                && let Some(target) = ops[idx].inputs.first_mut()
                && target.space == info.const_space
            {
                let delta = sext_off(target.offset, target.size);
                let resolved = i128::from(idx as u64) + i128::from(delta);
                if resolved > i128::from(idx as u64) && resolved < i128::from(op_count as u64) {
                    target.offset = (op_count - idx) as u64;
                    if target.size < 4 {
                        target.size = 4;
                    }
                }
            }
            break;
        }
    }
}

fn sext_off(raw: u64, size_bytes: u32) -> i64 {
    if size_bytes >= 8 || size_bytes == 0 {
        raw as i64
    } else {
        let shift = 64 - size_bytes * 8;
        ((raw << shift) as i64) >> shift
    }
}
