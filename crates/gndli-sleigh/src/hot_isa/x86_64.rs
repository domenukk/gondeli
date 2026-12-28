//! Fast pre-decoder for high-frequency `x86_64` instructions.
//!
//! Only executes when `ctx` equals the ISA's verified 64-bit long-mode default context
//! (`longMode=1, addrsize=2, opsize=1, rexprefix=0`).

use gndli_core::{Address, AddressSpaceId, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{
    const_vn, op_bin, op_copy, op_ctrl, op_load, op_store, op_un, ram_vn, uniq_vn,
};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

pub(super) const REG64_NAMES: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];

pub(super) const REG32_NAMES: [&str; 16] = [
    "EAX", "ECX", "EDX", "EBX", "ESP", "EBP", "ESI", "EDI", "R8D", "R9D", "R10D", "R11D", "R12D",
    "R13D", "R14D", "R15D",
];

pub(super) const REG16_NAMES: [&str; 16] = [
    "AX", "CX", "DX", "BX", "SP", "BP", "SI", "DI", "R8W", "R9W", "R10W", "R11W", "R12W", "R13W",
    "R14W", "R15W",
];

pub(super) const REG8_NAMES: [&str; 16] = [
    "AL", "CL", "DL", "BL", "SPL", "BPL", "SIL", "DIL", "R8B", "R9B", "R10B", "R11B", "R12B",
    "R13B", "R14B", "R15B",
];

const RSP_IDX: usize = 4;

/// Pre-resolved `x86_64` register and userop varnodes for [`crate::hot_isa`].
#[derive(Clone, Debug)]
pub(crate) struct X86HotTable {
    pub(super) expected_ctx: ContextState,
    pub(super) ram_sp: AddressSpaceId,
    pub(super) const_sp: AddressSpaceId,
    pub(super) uniq_sp: AddressSpaceId,
    pub(super) uniq_base: u64,
    pub(super) r64: [Varnode; 16],
    pub(super) r32: [Varnode; 16],
    pub(super) r16: [Varnode; 16],
    pub(super) r8: [Varnode; 16],
    pub(super) rip: Varnode,
    pub(super) cf: Varnode,
    pub(super) pf: Varnode,
    pub(super) zf: Varnode,
    pub(super) sf: Varnode,
    pub(super) of: Varnode,
    pub(super) if_flag: Option<Varnode>,
    swi_uop: Option<UserOpId>,
    pub(super) ud2_uop: Option<UserOpId>,
}

impl X86HotTable {
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if info.get_context_field(ctx, "longMode").unwrap_or(0) != 1
            || info.get_context_field(ctx, "addrsize").unwrap_or(0) != 2
            || info.get_context_field(ctx, "opsize").unwrap_or(0) != 1
            || info.get_context_field(ctx, "rexprefix").unwrap_or(1) != 0
        {
            return None;
        }
        // Require `default_context` to be a fixed point under `noflow` clearing.
        if ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != ctx {
            return None;
        }
        let dummy = Varnode {
            space: info.register_space,
            offset: 0,
            size: 1,
        };
        let mut r64 = [dummy; 16];
        let mut r32 = [dummy; 16];
        let mut r16 = [dummy; 16];
        let mut r8 = [dummy; 16];
        for i in 0..16 {
            let v64 = info.registers.varnode_by_name(REG64_NAMES[i])?;
            let v32 = info.registers.varnode_by_name(REG32_NAMES[i])?;
            let v16 = info.registers.varnode_by_name(REG16_NAMES[i])?;
            let v8 = info.registers.varnode_by_name(REG8_NAMES[i])?;
            if v64.size != 8 || v32.size != 4 || v16.size != 2 || v8.size != 1 {
                return None;
            }
            r64[i] = v64;
            r32[i] = v32;
            r16[i] = v16;
            r8[i] = v8;
        }
        let rip = info.registers.varnode_by_name("RIP")?;
        let cf = info.registers.varnode_by_name("CF")?;
        let pf = info.registers.varnode_by_name("PF")?;
        let zf = info.registers.varnode_by_name("ZF")?;
        let sf = info.registers.varnode_by_name("SF")?;
        let of = info.registers.varnode_by_name("OF")?;
        if rip.size != 8
            || cf.size != 1
            || pf.size != 1
            || zf.size != 1
            || sf.size != 1
            || of.size != 1
        {
            return None;
        }
        let find_uop = |want: &str| -> Option<UserOpId> {
            let idx = info.user_ops.iter().position(|name| name == want)?;
            match u32::try_from(idx) {
                Ok(id) => Some(UserOpId(id)),
                Err(_overflow) => None,
            }
        };
        let swi_uop = find_uop("swi");
        let ud2_uop = find_uop("invalidInstructionException");
        let if_flag = info
            .registers
            .varnode_by_name("IF")
            .filter(|vn| vn.size == 1);
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            (info.unique_base.wrapping_add(15)) & !15
        };
        Some(Self {
            expected_ctx: ctx,
            ram_sp: info.default_space,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            r64,
            r32,
            r16,
            r8,
            rip,
            cf,
            pf,
            zf,
            sf,
            of,
            if_flag,
            swi_uop,
            ud2_uop,
        })
    }

    #[inline]
    pub(crate) fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.is_empty() {
            return None;
        }
        let b0 = bytes[0];
        match b0 {
            0x90 => Some(self.finish(addr, 1, exec_only, "NOP", "", Vec::new())),
            0xc3 => {
                let rsp = self.r64[RSP_IDX];
                let ops = vec![
                    op_load(self.const_sp, self.ram_sp, self.rip, rsp),
                    op_bin(PcodeOp::IntAdd, rsp, rsp, const_vn(self.const_sp, 8, 8)),
                    op_ctrl(PcodeOp::Return, self.rip),
                ];
                Some(self.finish(addr, 1, exec_only, "RET", "", ops))
            }
            0xcc => {
                let uid = self.swi_uop?;
                let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
                let ops = vec![
                    PcodeInst {
                        op: PcodeOp::CallOther,
                        output: Some(tmp),
                        inputs: vec![
                            const_vn(self.const_sp, u64::from(uid.0), 4),
                            const_vn(self.const_sp, 3, 1),
                        ],
                        target_space: None,
                        user_op: Some(uid),
                    },
                    op_ctrl(PcodeOp::CallInd, tmp),
                    op_ctrl(PcodeOp::Return, const_vn(self.const_sp, 0, 1)),
                ];
                Some(self.finish(addr, 1, exec_only, "INT3", "", ops))
            }
            0xf4 => {
                let ops = vec![op_ctrl(
                    PcodeOp::Branch,
                    ram_vn(self.ram_sp, addr.offset, 8),
                )];
                Some(self.finish(addr, 1, exec_only, "HLT", "", ops))
            }
            0x50..=0x57 => Some(self.emit_push(addr, usize::from(b0 - 0x50), 1, exec_only)),
            0x58..=0x5f => Some(self.emit_pop(addr, usize::from(b0 - 0x58), 1, exec_only)),
            0x31 | 0x33 => self.decode_xor32(addr, bytes, RegRmPrefix::base(b0 == 0x33), exec_only),
            0x89 | 0x8b => self.decode_mov32(addr, bytes, RegRmPrefix::base(b0 == 0x8b), exec_only),
            0x41 => self.decode_rex_41(addr, bytes, exec_only),
            0x44 | 0x45 => {
                let op = *bytes.get(1)?;
                let rex_r = usize::from((b0 >> 2) & 1) << 3;
                let rex_b = usize::from(b0 & 1) << 3;
                match op {
                    0x31 | 0x33 => self.decode_xor32(
                        addr,
                        bytes,
                        RegRmPrefix::rex(rex_r, rex_b, op == 0x33),
                        exec_only,
                    ),
                    0x89 | 0x8b => self.decode_mov32(
                        addr,
                        bytes,
                        RegRmPrefix::rex(rex_r, rex_b, op == 0x8b),
                        exec_only,
                    ),
                    _ => None,
                }
            }
            0x48 | 0x49 | 0x4c | 0x4d => None,
            0x66 | 0x0f => self.decode_multibyte_nop(addr, bytes, exec_only),
            0xf3 if bytes.len() >= 4
                && bytes[1] == 0x0f
                && bytes[2] == 0x1e
                && bytes[3] == 0xfa =>
            {
                Some(self.finish(addr, 4, exec_only, "ENDBR64", "", Vec::new()))
            }
            _ => None,
        }
        .or_else(|| self.decode_ext(addr, bytes, exec_only))
    }

    fn decode_rex_41(&self, addr: Address, bytes: &[u8], exec_only: bool) -> Option<DecodedInst> {
        let op = *bytes.get(1)?;
        match op {
            0x50..=0x57 => Some(self.emit_push(addr, 8 + usize::from(op - 0x50), 2, exec_only)),
            0x58..=0x5f => Some(self.emit_pop(addr, 8 + usize::from(op - 0x58), 2, exec_only)),
            0x31 | 0x33 => {
                self.decode_xor32(addr, bytes, RegRmPrefix::rex(0, 8, op == 0x33), exec_only)
            }
            0x89 | 0x8b => {
                self.decode_mov32(addr, bytes, RegRmPrefix::rex(0, 8, op == 0x8b), exec_only)
            }
            _ => None,
        }
    }

    fn decode_multibyte_nop(
        &self,
        addr: Address,
        bytes: &[u8],
        exec_only: bool,
    ) -> Option<DecodedInst> {
        // Canonical Intel/AMD 2..=9 byte NOPs (exact match only).
        let (len, ops_txt): (u8, &'static str) = if bytes[0] == 0x66 {
            match *bytes.get(1)? {
                0x90 => (2, ""),
                0x0f if *bytes.get(2)? == 0x1f => match *bytes.get(3)? {
                    0x44 if bytes.get(4..6) == Some(&[0x00, 0x00]) => {
                        (6, "word ptr [RAX + RAX*0x1]")
                    }
                    0x84 if bytes.get(4..9) == Some(&[0x00, 0x00, 0x00, 0x00, 0x00]) => {
                        (9, "word ptr [RAX + RAX*0x1]")
                    }
                    _ => return None,
                },
                _ => return None,
            }
        } else {
            // bytes[0] == 0x0f
            if *bytes.get(1)? != 0x1f {
                return None;
            }
            match *bytes.get(2)? {
                0x00 => (3, "dword ptr [RAX]"),
                0x40 if *bytes.get(3)? == 0x00 => (4, "dword ptr [RAX]"),
                0x44 if bytes.get(3..5) == Some(&[0x00, 0x00]) => (5, "dword ptr [RAX + RAX*0x1]"),
                0x80 if bytes.get(3..7) == Some(&[0x00, 0x00, 0x00, 0x00]) => {
                    (7, "dword ptr [RAX]")
                }
                0x84 if bytes.get(3..8) == Some(&[0x00, 0x00, 0x00, 0x00, 0x00]) => {
                    (8, "dword ptr [RAX + RAX*0x1]")
                }
                _ => return None,
            }
        };
        Some(self.finish(addr, len, exec_only, "NOP", ops_txt, Vec::new()))
    }

    fn emit_push(&self, addr: Address, reg: usize, len: u8, exec_only: bool) -> DecodedInst {
        let rsp = self.r64[RSP_IDX];
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let ops = vec![
            op_copy(tmp, self.r64[reg]),
            op_bin(PcodeOp::IntSub, rsp, rsp, const_vn(self.const_sp, 8, 8)),
            op_store(self.const_sp, self.ram_sp, rsp, tmp),
        ];
        self.finish(addr, len, exec_only, "PUSH", REG64_NAMES[reg], ops)
    }

    fn emit_pop(&self, addr: Address, reg: usize, len: u8, exec_only: bool) -> DecodedInst {
        let rsp = self.r64[RSP_IDX];
        let tmp = uniq_vn(self.uniq_sp, self.uniq_base, 0, 8);
        let ops = vec![
            op_load(self.const_sp, self.ram_sp, tmp, rsp),
            op_bin(PcodeOp::IntAdd, rsp, rsp, const_vn(self.const_sp, 8, 8)),
            op_copy(self.r64[reg], tmp),
        ];
        self.finish(addr, len, exec_only, "POP", REG64_NAMES[reg], ops)
    }

    fn decode_mov32(
        &self,
        addr: Address,
        bytes: &[u8],
        pfx: RegRmPrefix,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let (dst, src) = pfx.decode_pair(bytes)?;
        let ops = vec![
            op_copy(self.r32[dst], self.r32[src]),
            op_un(PcodeOp::IntZExt, self.r64[dst], self.r32[dst]),
        ];
        let (mnem, ops_txt) = if exec_only {
            (String::new(), String::new())
        } else {
            (
                "MOV".to_string(),
                format!("{},{}", REG32_NAMES[dst], REG32_NAMES[src]),
            )
        };
        Some(DecodedInst {
            addr,
            len: (pfx.prefix_len + 2) as u8,
            mnemonic: mnem,
            operands_text: ops_txt,
            ops,
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        })
    }

    fn decode_xor32(
        &self,
        addr: Address,
        bytes: &[u8],
        pfx: RegRmPrefix,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        let (dst, src) = pfx.decode_pair(bytes)?;
        let d32 = self.r32[dst];
        let s32 = self.r32[src];
        let d64 = self.r64[dst];
        let t0 = uniq_vn(self.uniq_sp, self.uniq_base, 0, 4);
        let t1 = uniq_vn(self.uniq_sp, self.uniq_base, 1, 1);
        let t2 = uniq_vn(self.uniq_sp, self.uniq_base, 2, 1);
        let ops = vec![
            op_copy(self.cf, const_vn(self.const_sp, 0, 1)),
            op_copy(self.of, const_vn(self.const_sp, 0, 1)),
            op_bin(PcodeOp::IntXor, d32, d32, s32),
            op_un(PcodeOp::IntZExt, d64, d32),
            op_bin(
                PcodeOp::IntSLess,
                self.sf,
                d32,
                const_vn(self.const_sp, 0, 4),
            ),
            op_bin(
                PcodeOp::IntEqual,
                self.zf,
                d32,
                const_vn(self.const_sp, 0, 4),
            ),
            op_bin(PcodeOp::IntAnd, t0, d32, const_vn(self.const_sp, 0xff, 4)),
            op_un(PcodeOp::PopCount, t1, t0),
            op_bin(PcodeOp::IntAnd, t2, t1, const_vn(self.const_sp, 1, 1)),
            op_bin(
                PcodeOp::IntEqual,
                self.pf,
                t2,
                const_vn(self.const_sp, 0, 1),
            ),
        ];
        let (mnem, ops_txt) = if exec_only {
            (String::new(), String::new())
        } else {
            (
                "XOR".to_string(),
                format!("{},{}", REG32_NAMES[dst], REG32_NAMES[src]),
            )
        };
        Some(DecodedInst {
            addr,
            len: (pfx.prefix_len + 2) as u8,
            mnemonic: mnem,
            operands_text: ops_txt,
            ops,
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        })
    }

    #[inline]
    pub(super) fn finish(
        &self,
        addr: Address,
        len: u8,
        exec_only: bool,
        mnem: &'static str,
        ops_txt: &'static str,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        self.finish_owned(
            addr,
            len,
            exec_only,
            mnem,
            if exec_only {
                String::new()
            } else {
                ops_txt.to_string()
            },
            ops,
        )
    }

    #[inline]
    pub(super) fn finish_owned(
        &self,
        addr: Address,
        len: u8,
        exec_only: bool,
        mnem: &'static str,
        operands_text: String,
        ops: Vec<PcodeInst>,
    ) -> DecodedInst {
        DecodedInst {
            addr,
            len,
            mnemonic: if exec_only {
                String::new()
            } else {
                mnem.to_string()
            },
            operands_text,
            ops,
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct RegRmPrefix {
    prefix_len: usize,
    rex_r: usize,
    rex_b: usize,
    reg_is_dst: bool,
}

impl RegRmPrefix {
    const fn base(reg_is_dst: bool) -> Self {
        Self {
            prefix_len: 0,
            rex_r: 0,
            rex_b: 0,
            reg_is_dst,
        }
    }

    const fn rex(rex_r: usize, rex_b: usize, reg_is_dst: bool) -> Self {
        Self {
            prefix_len: 1,
            rex_r,
            rex_b,
            reg_is_dst,
        }
    }

    fn decode_pair(self, bytes: &[u8]) -> Option<(usize, usize)> {
        let modrm = *bytes.get(self.prefix_len + 1)?;
        if (modrm & 0xc0) != 0xc0 {
            return None;
        }
        let reg = self.rex_r | usize::from((modrm >> 3) & 7);
        let rm = self.rex_b | usize::from(modrm & 7);
        Some(if self.reg_is_dst {
            (reg, rm)
        } else {
            (rm, reg)
        })
    }
}
