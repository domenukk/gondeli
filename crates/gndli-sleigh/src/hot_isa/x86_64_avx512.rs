// SPDX-License-Identifier: MIT OR Apache-2.0
//! Always-on `x86_64` AVX-512 EVEX and VEX opmask (`k0..k7`) pre-decoder emitting
//! a single `CALLOTHER x86_avx512_exec(meta, ea_base, disp8_sext)` P-Code op.

#![forbid(unsafe_code)]

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, Varnode};

use crate::context::ContextState;
use crate::hot_isa::{const_vn, op_bin, uniq_vn};
use crate::isa::IsaInfo;
use crate::model::{DecodedInst, PcodeInst, PcodeOp, UserOpId};

/// Registered SLEIGH `CALLOTHER` user-op name for AVX-512 EVEX and VEX opmask execution.
pub(crate) const AVX512_USER_OP_NAME: &str = "x86_avx512_exec";

const X64_ADDR_BITS: u32 = 64;
const MAX_X86_INSN_LEN: usize = 15;
const USEROP_ID_SIZE: u32 = 4;
const QWORD_SIZE: u32 = 8;

const KIND_EVEX: u64 = 0;
const KIND_VEX_KMASK: u64 = 1;

const FLAG_HAS_MEM: u64 = 1 << 0;
const FLAG_HAS_IMM8: u64 = 1 << 1;
const FLAG_DISP8_COMPRESSED: u64 = 1 << 2;
const FLAG_HAS_FS: u64 = 1 << 3;
const FLAG_HAS_GS: u64 = 1 << 4;
const FLAG_RIP_REL: u64 = 1 << 5;

const REG64_NAMES: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];

/// Ensures [`AVX512_USER_OP_NAME`] is registered on little-endian 64-bit x86-64 ISAs.
pub(crate) fn register_user_op(
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    user_ops: &mut Vec<String>,
) {
    if arch == ArchId::X86_64
        && endian == Endianness::Little
        && addr_bits == X64_ADDR_BITS
        && !user_ops.iter().any(|name| name == AVX512_USER_OP_NAME)
    {
        user_ops.push(AVX512_USER_OP_NAME.to_string());
    }
}

/// Looks up the [`UserOpId`] of [`AVX512_USER_OP_NAME`] inside `user_ops`.
pub(crate) fn find_user_op(user_ops: &[String]) -> Option<UserOpId> {
    let idx = user_ops
        .iter()
        .position(|name| name == AVX512_USER_OP_NAME)?;
    match u32::try_from(idx) {
        Ok(id) => Some(UserOpId(id)),
        Err(_overflow) => None,
    }
}

/// Pre-resolved `x86_64` AVX-512 EVEX & VEX opmask pre-decoder table.
#[derive(Clone, Debug)]
pub(crate) struct X86Avx512Table {
    expected_ctx: ContextState,
    const_sp: AddressSpaceId,
    uniq_sp: AddressSpaceId,
    uniq_base: u64,
    r64: [Varnode; 16],
    avx512_op: UserOpId,
}

#[derive(Clone, Copy)]
struct ParsedPrefix {
    kind: u64,
    p0: u8,
    p1: u8,
    p2: u8,
    opcode: u8,
    modrm_off: usize,
    seg_flags: u64,
    has_imm8: bool,
}

struct ParsedModRm {
    modrm: u8,
    next_off: usize,
    ea_ops: Vec<PcodeInst>,
    ea_vn: Varnode,
    disp8_sext: u64,
    mem_flags: u64,
    rip_disp32: Option<i64>,
}

impl X86Avx512Table {
    /// Builds an [`X86Avx512Table`] for a 64-bit little-endian x86-64 ISA.
    pub(crate) fn build(info: &IsaInfo) -> Option<Self> {
        let ctx = info.default_context;
        if info.get_context_field(ctx, "longMode").unwrap_or(0) != 1
            || info.get_context_field(ctx, "addrsize").unwrap_or(0) != 2
            || info.get_context_field(ctx, "opsize").unwrap_or(0) != 1
            || info.get_context_field(ctx, "rexprefix").unwrap_or(1) != 0
        {
            return None;
        }
        if ctx.apply_noflow_clear(info.noflow_mask, info.default_context) != ctx {
            return None;
        }
        let avx512_op = find_user_op(&info.user_ops)?;
        let dummy = Varnode {
            space: info.register_space,
            offset: 0,
            size: QWORD_SIZE,
        };
        let mut r64 = [dummy; 16];
        for i in 0..16 {
            let vn = info.registers.varnode_by_name(REG64_NAMES[i])?;
            if vn.size != QWORD_SIZE {
                return None;
            }
            r64[i] = vn;
        }
        let uniq_base = if info.unique_base == 0 {
            0x1000
        } else {
            (info.unique_base.wrapping_add(15)) & !15
        };
        Some(Self {
            expected_ctx: ctx,
            const_sp: info.const_space,
            uniq_sp: info.unique_space,
            uniq_base,
            r64,
            avx512_op,
        })
    }

    /// Attempts to decode one AVX-512 EVEX or VEX opmask (`k0..k7`) instruction.
    #[inline]
    pub(crate) fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
        exec_only: bool,
    ) -> Option<DecodedInst> {
        if ctx != self.expected_ctx || bytes.len() < 4 {
            return None;
        }
        let b0 = bytes[0];
        if !matches!(b0, 0x62 | 0xc4 | 0xc5 | 0x64 | 0x65) {
            return None;
        }
        let parsed = parse_prefix_and_opcode(bytes)?;
        let modrm_res = self.parse_modrm(bytes, &parsed)?;
        let imm8 = if parsed.has_imm8 {
            *bytes.get(modrm_res.next_off)?
        } else {
            0
        };
        let total_len = modrm_res.next_off + usize::from(parsed.has_imm8);
        if total_len > MAX_X86_INSN_LEN || total_len > bytes.len() {
            return None;
        }

        // Validate EVEX L'L for register-direct without embedded rounding / SAE.
        if parsed.kind == KIND_EVEX {
            let ll = (parsed.p2 >> 5) & 3;
            let b_bit = (parsed.p2 >> 4) & 1;
            let is_mem = (modrm_res.mem_flags & FLAG_HAS_MEM) != 0;
            if ll == 3 && (is_mem || b_bit == 0) {
                return None;
            }
        }

        let mut flags = parsed.seg_flags | modrm_res.mem_flags;
        if parsed.has_imm8 {
            flags |= FLAG_HAS_IMM8;
        }
        let meta = pack_meta(&parsed, modrm_res.modrm, imm8, flags);

        let mut ops = modrm_res.ea_ops;
        let ea_vn = if let Some(disp) = modrm_res.rip_disp32 {
            let rip_target = addr
                .offset
                .wrapping_add(total_len as u64)
                .wrapping_add(disp as u64);
            const_vn(self.const_sp, rip_target, QWORD_SIZE)
        } else {
            modrm_res.ea_vn
        };
        ops.push(PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                const_vn(self.const_sp, u64::from(self.avx512_op.0), USEROP_ID_SIZE),
                const_vn(self.const_sp, meta, QWORD_SIZE),
                ea_vn,
                const_vn(self.const_sp, modrm_res.disp8_sext, QWORD_SIZE),
            ],
            target_space: None,
            user_op: Some(self.avx512_op),
        });

        let (mnemonic, operands_text) = if exec_only {
            (String::new(), String::new())
        } else {
            format_disasm(&parsed, modrm_res.modrm, imm8)
        };
        Some(DecodedInst {
            addr,
            len: total_len as u8,
            mnemonic,
            operands_text,
            ops,
            delay_slot_bytes: 0,
            next_context: self.expected_ctx,
            context_commits: Vec::new(),
        })
    }

    fn parse_modrm(&self, bytes: &[u8], p: &ParsedPrefix) -> Option<ParsedModRm> {
        let modrm = *bytes.get(p.modrm_off)?;
        let md = modrm >> 6;
        let rm = modrm & 7;
        let rex_b = usize::from(((p.p0 >> 5) & 1) ^ 1) << 3;
        let rex_x = usize::from(((p.p0 >> 6) & 1) ^ 1) << 3;
        let mut cur = p.modrm_off + 1;

        if md == 3 {
            return Some(ParsedModRm {
                modrm,
                next_off: cur,
                ea_ops: Vec::new(),
                ea_vn: const_vn(self.const_sp, 0, QWORD_SIZE),
                disp8_sext: 0,
                mem_flags: 0,
                rip_disp32: None,
            });
        }

        let mut ops = Vec::with_capacity(4);
        let mut next_slot = 0u64;
        let mut alloc_tmp = || {
            let v = uniq_vn(self.uniq_sp, self.uniq_base, next_slot, QWORD_SIZE);
            next_slot += 1;
            v
        };

        let mut ea_vn: Option<Varnode> = None;
        let mut disp_bytes = match md {
            1 => 1usize,
            2 => 4usize,
            _ => 0usize,
        };
        let mut rip_disp32: Option<i64> = None;
        let mut mem_flags = FLAG_HAS_MEM;

        if rm == 4 {
            let sib = *bytes.get(cur)?;
            cur += 1;
            let scale = (sib >> 6) & 3;
            let idx_low = (sib >> 3) & 7;
            let base_low = sib & 7;
            let idx = rex_x | usize::from(idx_low);
            let base = rex_b | usize::from(base_low);

            if md == 0 && base_low == 5 {
                disp_bytes = 4;
            } else {
                ea_vn = Some(self.r64[base]);
            }
            if idx != 4 {
                let idx_vn = if scale == 0 {
                    self.r64[idx]
                } else {
                    let t = alloc_tmp();
                    ops.push(op_bin(
                        PcodeOp::IntLeft,
                        t,
                        self.r64[idx],
                        const_vn(self.const_sp, u64::from(scale), QWORD_SIZE),
                    ));
                    t
                };
                ea_vn = match ea_vn {
                    Some(prev) => {
                        let t = alloc_tmp();
                        ops.push(op_bin(PcodeOp::IntAdd, t, prev, idx_vn));
                        Some(t)
                    }
                    None => Some(idx_vn),
                };
            }
        } else if md == 0 && rm == 5 {
            let d = read_i32_le(bytes, cur)?;
            cur += 4;
            rip_disp32 = Some(i64::from(d));
            mem_flags |= FLAG_RIP_REL;
        } else {
            ea_vn = Some(self.r64[rex_b | usize::from(rm)]);
        }

        let mut disp8_sext = 0u64;
        if disp_bytes == 1 {
            let raw = *bytes.get(cur)?;
            cur += 1;
            let sext = i64::from(raw as i8) as u64;
            if p.kind == KIND_EVEX {
                disp8_sext = sext;
                mem_flags |= FLAG_DISP8_COMPRESSED;
            } else if sext != 0 {
                ea_vn = match ea_vn {
                    Some(prev) => {
                        let t = alloc_tmp();
                        ops.push(op_bin(
                            PcodeOp::IntAdd,
                            t,
                            prev,
                            const_vn(self.const_sp, sext, QWORD_SIZE),
                        ));
                        Some(t)
                    }
                    None => Some(const_vn(self.const_sp, sext, QWORD_SIZE)),
                };
            }
        } else if disp_bytes == 4 {
            let d = i64::from(read_i32_le(bytes, cur)?) as u64;
            cur += 4;
            if d != 0 || ea_vn.is_none() {
                ea_vn = match ea_vn {
                    Some(prev) => {
                        let t = alloc_tmp();
                        ops.push(op_bin(
                            PcodeOp::IntAdd,
                            t,
                            prev,
                            const_vn(self.const_sp, d, QWORD_SIZE),
                        ));
                        Some(t)
                    }
                    None => Some(const_vn(self.const_sp, d, QWORD_SIZE)),
                };
            }
        }

        let final_ea = ea_vn.unwrap_or_else(|| const_vn(self.const_sp, 0, QWORD_SIZE));
        Some(ParsedModRm {
            modrm,
            next_off: cur,
            ea_ops: ops,
            ea_vn: final_ea,
            disp8_sext,
            mem_flags,
            rip_disp32,
        })
    }
}

fn read_i32_le(bytes: &[u8], off: usize) -> Option<i32> {
    let s = bytes.get(off..off + 4)?;
    Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_prefix_and_opcode(bytes: &[u8]) -> Option<ParsedPrefix> {
    let mut pos = 0usize;
    let mut seg_flags = 0u64;
    if let Some(&seg) = bytes.first() {
        if seg == 0x64 {
            seg_flags = FLAG_HAS_FS;
            pos = 1;
        } else if seg == 0x65 {
            seg_flags = FLAG_HAS_GS;
            pos = 1;
        }
    }
    let lead = *bytes.get(pos)?;
    match lead {
        0x62 => {
            let p0 = *bytes.get(pos + 1)?;
            let p1 = *bytes.get(pos + 2)?;
            let p2 = *bytes.get(pos + 3)?;
            let opcode = *bytes.get(pos + 4)?;
            let mm = p0 & 0x03;
            // Strict AVX-512 EVEX validation: P0[3:2] == 0, mm in 1..=3, P1[2] == 1.
            if (p0 & 0x0c) != 0 || mm == 0 || (p1 & 0x04) == 0 {
                return None;
            }
            let has_imm8 = evex_has_imm8(mm, opcode);
            Some(ParsedPrefix {
                kind: KIND_EVEX,
                p0,
                p1,
                p2,
                opcode,
                modrm_off: pos + 5,
                seg_flags,
                has_imm8,
            })
        }
        0xc5 => {
            let b1 = *bytes.get(pos + 1)?;
            let opcode = *bytes.get(pos + 2)?;
            let pp = b1 & 0x03;
            let l_bit = (b1 >> 2) & 1;
            if !is_vex_kmask_opcode(1, opcode, pp, l_bit) {
                return None;
            }
            let p0 = (b1 & 0x80) | 0x70 | 0x01;
            let p1 = b1 & 0x7f;
            Some(ParsedPrefix {
                kind: KIND_VEX_KMASK,
                p0,
                p1,
                p2: 0,
                opcode,
                modrm_off: pos + 3,
                seg_flags,
                has_imm8: false,
            })
        }
        0xc4 => {
            let b1 = *bytes.get(pos + 1)?;
            let b2 = *bytes.get(pos + 2)?;
            let opcode = *bytes.get(pos + 3)?;
            let mm = b1 & 0x1f;
            let pp = b2 & 0x03;
            let l_bit = (b2 >> 2) & 1;
            if !is_vex_kmask_opcode(mm, opcode, pp, l_bit) {
                return None;
            }
            let p0 = (b1 & 0xe0) | 0x10 | (mm & 0x03);
            let has_imm8 = mm == 3;
            Some(ParsedPrefix {
                kind: KIND_VEX_KMASK,
                p0,
                p1: b2,
                p2: 0,
                opcode,
                modrm_off: pos + 4,
                seg_flags,
                has_imm8,
            })
        }
        _ => None,
    }
}

#[inline]
const fn evex_has_imm8(mm: u8, opcode: u8) -> bool {
    match mm {
        1 => matches!(opcode, 0x70..=0x73 | 0xc2 | 0xc4 | 0xc5 | 0xc6),
        3 => true,
        _ => false,
    }
}

#[inline]
const fn is_vex_kmask_opcode(mm: u8, opcode: u8, pp: u8, l_bit: u8) -> bool {
    match mm {
        1 => match opcode {
            0x41 | 0x42 | 0x45 | 0x46 | 0x47 | 0x4a | 0x4b => l_bit == 1 && pp <= 1,
            0x44 | 0x90 | 0x91 | 0x98 | 0x99 => l_bit == 0 && pp <= 1,
            0x92 | 0x93 => l_bit == 0 && matches!(pp, 0 | 1 | 3),
            _ => false,
        },
        3 => l_bit == 0 && pp == 1 && matches!(opcode, 0x30..=0x33),
        _ => false,
    }
}

#[inline]
const fn pack_meta(p: &ParsedPrefix, modrm: u8, imm8: u8, flags: u64) -> u64 {
    (p.kind & 0xff)
        | ((p.p0 as u64) << 8)
        | ((p.p1 as u64) << 16)
        | ((p.p2 as u64) << 24)
        | ((p.opcode as u64) << 32)
        | ((modrm as u64) << 40)
        | ((imm8 as u64) << 48)
        | ((flags & 0xff) << 56)
}

fn format_disasm(p: &ParsedPrefix, modrm: u8, imm8: u8) -> (String, String) {
    let reg = (((p.p0 >> 4) & 1) ^ 1) << 4 | (((p.p0 >> 7) & 1) ^ 1) << 3 | ((modrm >> 3) & 7);
    if p.kind == KIND_VEX_KMASK {
        let w = (p.p1 >> 7) != 0;
        let pp = p.p1 & 3;
        let suffix = match (p.p0 & 3, p.opcode, w, pp) {
            (3, 0x30 | 0x32, false, _) => "B",
            (3, 0x30 | 0x32, true, _) => "W",
            (3, 0x31 | 0x33, false, _) => "D",
            (3, 0x31 | 0x33, true, _) => "Q",
            (1, 0x92 | 0x93, false, 3) => "D",
            (1, 0x92 | 0x93, true, 3) => "Q",
            (_, _, false, 0) => "W",
            (_, _, false, 1) => "B",
            (_, _, true, 1) => "D",
            _ => "Q",
        };
        let stem = match (p.p0 & 3, p.opcode) {
            (1, 0x41) => "KAND",
            (1, 0x42) => "KANDN",
            (1, 0x44) => "KNOT",
            (1, 0x45) => "KOR",
            (1, 0x46) => "KXNOR",
            (1, 0x47) => "KXOR",
            (1, 0x4a) => "KADD",
            (1, 0x4b) => "KUNPCK",
            (1, 0x90..=0x93) => "KMOV",
            (1, 0x98) => "KORTEST",
            (1, 0x99) => "KTEST",
            (3, 0x30 | 0x31) => "KSHIFTR",
            (3, 0x32 | 0x33) => "KSHIFTL",
            _ => "KOP",
        };
        let mnem = format!("{stem}{suffix}");
        let ops = if p.has_imm8 {
            format!("K{},K{},{imm8:#x}", reg & 7, modrm & 7)
        } else {
            format!("K{},K{}", reg & 7, modrm & 7)
        };
        return (mnem, ops);
    }
    let vl_pfx = match (p.p2 >> 5) & 3 {
        0 => "XMM",
        1 => "YMM",
        _ => "ZMM",
    };
    let k = p.p2 & 7;
    let z = if (p.p2 & 0x80) != 0 { "{z}" } else { "" };
    let mask_txt = if k != 0 {
        format!("{{k{k}}}{z}")
    } else {
        String::new()
    };
    let mnem = format!("EVEX.{:02X}.{:02X}", p.p0 & 3, p.opcode);
    let ops = format!("{vl_pfx}{reg}{mask_txt}");
    (mnem, ops)
}
