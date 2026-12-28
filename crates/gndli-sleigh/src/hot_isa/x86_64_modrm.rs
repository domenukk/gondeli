//! ModR/M, SIB, effective-address, and operand formatting helpers for `x86_64` `hot_isa`.

use gndli_core::Varnode;

use crate::hot_isa::{const_vn, op_bin, op_copy, op_load, op_store, ram_vn, uniq_vn};
use crate::model::{PcodeInst, PcodeOp};

use super::x86_64::{REG8_NAMES, REG16_NAMES, REG32_NAMES, REG64_NAMES, X86HotTable};

pub(super) struct ModRmMem {
    pub(super) len: usize,
    pub(super) base: Option<usize>,
    pub(super) index: Option<SibIndex>,
    pub(super) disp: i64,
    pub(super) rip_rel: bool,
}

#[derive(Clone, Copy)]
pub(super) struct SibIndex {
    pub(super) reg: usize,
    pub(super) scale: u8,
}

pub(super) enum ModRm {
    Reg { reg: usize, rm: usize, len: usize },
    Mem { reg: usize, mem: ModRmMem },
}

impl ModRm {
    #[inline]
    pub(super) const fn reg_and_len(&self) -> (usize, usize) {
        match self {
            Self::Reg { reg, len, .. } => (*reg, *len),
            Self::Mem { reg, mem } => (*reg, mem.len),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RexInfo {
    pub(super) has_rex: bool,
    pub(super) w: bool,
    pub(super) r: usize,
    pub(super) x: usize,
    pub(super) b: usize,
}

impl RexInfo {
    pub(super) const NONE: Self = Self {
        has_rex: false,
        w: false,
        r: 0,
        x: 0,
        b: 0,
    };

    #[inline]
    pub(super) const fn from_byte(b: u8) -> Self {
        Self {
            has_rex: true,
            w: (b & 8) != 0,
            r: ((b >> 2) as usize & 1) << 3,
            x: ((b >> 1) as usize & 1) << 3,
            b: (b as usize & 1) << 3,
        }
    }
}

impl X86HotTable {
    pub(super) fn emit_ea(
        &self,
        ops: &mut Vec<PcodeInst>,
        mem: &ModRmMem,
        next_ip: u64,
        exec_only: bool,
        slot: u64,
    ) -> (Varnode, String) {
        if mem.rip_rel {
            let ea = next_ip.wrapping_add(mem.disp as u64);
            let txt = if exec_only {
                String::new()
            } else {
                format!("[{}]", fmt_x86_imm(ea as i64, true))
            };
            return (const_vn(self.const_sp, ea, 8), txt);
        }
        let mut cur: Option<Varnode> = mem.base.map(|b| self.r64[b]);
        let mut s = String::new();
        if !exec_only && let Some(b) = mem.base {
            s.push_str(REG64_NAMES[b]);
        }
        if let Some(sib) = mem.index {
            let iv = if sib.scale == 1 {
                self.r64[sib.reg]
            } else {
                let ts = uniq_vn(self.uniq_sp, self.uniq_base, 10 + slot, 8);
                ops.push(op_bin(
                    PcodeOp::IntMult,
                    ts,
                    self.r64[sib.reg],
                    const_vn(self.const_sp, u64::from(sib.scale), 8),
                ));
                ts
            };
            cur = Some(match cur {
                Some(prev) => {
                    let ta = uniq_vn(self.uniq_sp, self.uniq_base, 11 + slot, 8);
                    ops.push(op_bin(PcodeOp::IntAdd, ta, prev, iv));
                    ta
                }
                None => iv,
            });
            if !exec_only {
                if !s.is_empty() {
                    s.push_str(" + ");
                }
                s.push_str(&format!("{}*{:#x}", REG64_NAMES[sib.reg], sib.scale));
            }
        }
        if mem.disp != 0 || cur.is_none() {
            let dv = const_vn(self.const_sp, mem.disp as u64, 8);
            cur = Some(match cur {
                Some(prev) => {
                    let ta = uniq_vn(self.uniq_sp, self.uniq_base, 12 + slot, 8);
                    ops.push(op_bin(PcodeOp::IntAdd, ta, prev, dv));
                    ta
                }
                None => dv,
            });
            if !exec_only {
                let d_txt = fmt_x86_imm(mem.disp, mem.disp < 0);
                if s.is_empty() {
                    s.push_str(&d_txt);
                } else if mem.base.is_none() {
                    s = format!("{d_txt} + {s}");
                } else {
                    s.push_str(" + ");
                    s.push_str(&d_txt);
                }
            }
        }
        let vn = cur.unwrap_or_else(|| const_vn(self.const_sp, 0, 8));
        (
            vn,
            if exec_only {
                String::new()
            } else {
                format!("[{s}]")
            },
        )
    }

    pub(super) const fn const_ram_addr(mem: &ModRmMem, next_ip: u64) -> Option<u64> {
        if mem.rip_rel {
            Some(next_ip.wrapping_add(mem.disp as u64))
        } else if mem.base.is_none() && mem.index.is_none() {
            Some(mem.disp as u64)
        } else {
            None
        }
    }

    pub(super) fn read_rm(
        &self,
        ops: &mut Vec<PcodeInst>,
        m: &ModRm,
        next_ip: u64,
        is_64: bool,
        exec_only: bool,
        slot: u64,
    ) -> (Varnode, String) {
        let sz = if is_64 { 8 } else { 4 };
        self.read_rm_sized(ops, m, next_ip, sz, exec_only, slot)
    }

    pub(super) fn read_rm_sized(
        &self,
        ops: &mut Vec<PcodeInst>,
        m: &ModRm,
        next_ip: u64,
        sz: u32,
        exec_only: bool,
        slot: u64,
    ) -> (Varnode, String) {
        match m {
            ModRm::Reg { rm, .. } => {
                let vn = match sz {
                    1 => self.r8[*rm],
                    2 => self.r16[*rm],
                    4 => self.r32[*rm],
                    _ => self.r64[*rm],
                };
                let name = if exec_only {
                    String::new()
                } else {
                    match sz {
                        1 => REG8_NAMES[*rm].to_string(),
                        2 => REG16_NAMES[*rm].to_string(),
                        4 => REG32_NAMES[*rm].to_string(),
                        _ => REG64_NAMES[*rm].to_string(),
                    }
                };
                (vn, name)
            }
            ModRm::Mem { mem, .. } => {
                let pfx = ptr_prefix(sz);
                if let Some(ea) = Self::const_ram_addr(mem, next_ip) {
                    let rv = ram_vn(self.ram_sp, ea, sz);
                    let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1 + slot, sz);
                    ops.push(op_copy(tv, rv));
                    return (
                        tv,
                        if exec_only {
                            String::new()
                        } else {
                            format!("{pfx}[{}]", fmt_x86_imm(ea as i64, true))
                        },
                    );
                }
                let (ea, et) = self.emit_ea(ops, mem, next_ip, exec_only, slot);
                let tv = uniq_vn(self.uniq_sp, self.uniq_base, 1 + slot, sz);
                ops.push(op_load(self.const_sp, self.ram_sp, tv, ea));
                (
                    tv,
                    if exec_only {
                        String::new()
                    } else {
                        format!("{pfx}{et}")
                    },
                )
            }
        }
    }

    pub(super) fn write_rm(
        &self,
        ops: &mut Vec<PcodeInst>,
        m: &ModRm,
        next_ip: u64,
        val: Varnode,
        is_64: bool,
        exec_only: bool,
    ) -> String {
        let sz = if is_64 { 8 } else { 4 };
        match m {
            ModRm::Reg { rm, .. } => {
                self.write_reg_res(ops, *rm, val, is_64);
                if exec_only {
                    String::new()
                } else {
                    reg_name(*rm, is_64).to_string()
                }
            }
            ModRm::Mem { mem, .. } => {
                let pfx = ptr_prefix(sz);
                if let Some(ea) = Self::const_ram_addr(mem, next_ip) {
                    ops.push(op_copy(ram_vn(self.ram_sp, ea, sz), val));
                    return if exec_only {
                        String::new()
                    } else {
                        format!("{pfx}[{}]", fmt_x86_imm(ea as i64, true))
                    };
                }
                let (ea, et) = self.emit_ea(ops, mem, next_ip, exec_only, 0);
                ops.push(op_store(self.const_sp, self.ram_sp, ea, val));
                if exec_only {
                    String::new()
                } else {
                    format!("{pfx}{et}")
                }
            }
        }
    }

    pub(super) fn write_rm8(
        &self,
        ops: &mut Vec<PcodeInst>,
        m: &ModRm,
        next_ip: u64,
        val: Varnode,
        exec_only: bool,
    ) -> String {
        match m {
            ModRm::Reg { rm, .. } => {
                ops.push(op_copy(self.r8[*rm], val));
                if exec_only {
                    String::new()
                } else {
                    REG8_NAMES[*rm].to_string()
                }
            }
            ModRm::Mem { mem, .. } => {
                if let Some(ea) = Self::const_ram_addr(mem, next_ip) {
                    ops.push(op_copy(ram_vn(self.ram_sp, ea, 1), val));
                    return if exec_only {
                        String::new()
                    } else {
                        format!("byte ptr [{}]", fmt_x86_imm(ea as i64, true))
                    };
                }
                let (ea, et) = self.emit_ea(ops, mem, next_ip, exec_only, 0);
                ops.push(op_store(self.const_sp, self.ram_sp, ea, val));
                if exec_only {
                    String::new()
                } else {
                    format!("byte ptr {et}")
                }
            }
        }
    }
}

pub(super) fn decode_modrm(bytes: &[u8], off: usize, rex: RexInfo) -> Option<ModRm> {
    let modrm = *bytes.get(off)?;
    let md = (modrm >> 6) & 3;
    let reg = rex.r | usize::from((modrm >> 3) & 7);
    let rm_lo = modrm & 7;
    if md == 3 {
        return Some(ModRm::Reg {
            reg,
            rm: rex.b | usize::from(rm_lo),
            len: 1,
        });
    }
    let mut pos = off + 1;
    let (base, index, disp_len, rip_rel) = if rm_lo == 4 {
        let sib = *bytes.get(pos)?;
        pos += 1;
        let scale = 1u8 << ((sib >> 6) & 3);
        let idx_full = rex.x | usize::from((sib >> 3) & 7);
        let base_lo = sib & 7;
        let index = if idx_full == 4 {
            None
        } else {
            Some(SibIndex {
                reg: idx_full,
                scale,
            })
        };
        if md == 0 && base_lo == 5 {
            (None, index, 4usize, false)
        } else {
            let dl = if md == 1 {
                1
            } else if md == 2 {
                4
            } else {
                0
            };
            (Some(rex.b | usize::from(base_lo)), index, dl, false)
        }
    } else if md == 0 && rm_lo == 5 {
        (None, None, 4usize, true)
    } else {
        let dl = if md == 1 {
            1
        } else if md == 2 {
            4
        } else {
            0
        };
        (Some(rex.b | usize::from(rm_lo)), None, dl, false)
    };
    if bytes.len() < pos + disp_len {
        return None;
    }
    let disp = match disp_len {
        1 => i64::from(bytes[pos] as i8),
        4 => i64::from(i32::from_le_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ])),
        _ => 0,
    };
    Some(ModRm::Mem {
        reg,
        mem: ModRmMem {
            len: pos + disp_len - off,
            base,
            index,
            disp,
            rip_rel,
        },
    })
}

#[inline]
const fn ptr_prefix(sz: u32) -> &'static str {
    match sz {
        1 => "byte ptr ",
        2 => "word ptr ",
        4 => "dword ptr ",
        _ => "qword ptr ",
    }
}

#[inline]
pub(super) const fn reg_name(idx: usize, is_64: bool) -> &'static str {
    if is_64 {
        REG64_NAMES[idx]
    } else {
        REG32_NAMES[idx]
    }
}

pub(super) fn fmt_x86_imm(v: i64, signed_neg: bool) -> String {
    if signed_neg && v < 0 {
        format!("-{:#x}", v.unsigned_abs())
    } else {
        format!("{:#x}", v as u64)
    }
}
