//! Minimal, self-contained, zero-`unsafe` x86_64 machine-code assembler for Tier-1 baseline
//! code generation.
//!
//! Only emits baseline x86_64 instructions (`REX`, `ModR/M`, `SIB`, `rel32` branches), avoiding
//! host-specific ISA extensions unless explicitly gated by the caller.

#![cfg(all(
    feature = "cit-runtime",
    target_arch = "x86_64",
    not(target_family = "wasm")
))]

/// Opaque forward/backward branch label managed by [`X64Asm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Label(usize);

/// General-purpose 64-bit x86_64 register encodings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Reg {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Reg {
    #[inline]
    const fn lo(self) -> u8 {
        (self as u8) & 7
    }

    #[inline]
    const fn raw(self) -> u8 {
        self as u8
    }
}

/// Standard x86_64 4-bit condition codes (`0x00..=0x0F`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Cc {
    O = 0x0,  // signed overflow
    B = 0x2,  // unsigned below (<) / carry
    Ae = 0x3, // unsigned above or equal (>=)
    E = 0x4,  // equal / zero
    Ne = 0x5, // not equal / not zero
    Be = 0x6, // unsigned below or equal (<=)
    A = 0x7,  // unsigned above (>)
    L = 0xC,  // signed less (<)
    Le = 0xE, // signed less or equal (<=)
}

#[derive(Clone, Copy, Debug)]
struct Fixup {
    /// Byte offset of the 4-byte `rel32` displacement field inside `buf`.
    disp_off: usize,
    label: Label,
}

/// Compact x86_64 byte emitter with forward/backward `rel32` label resolution.
#[derive(Debug, Default)]
pub(crate) struct X64Asm {
    buf: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}

impl X64Asm {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            labels: Vec::new(),
            fixups: Vec::new(),
        }
    }

    /// Clears the code buffer, labels, and fixups while retaining allocated capacities for reuse.
    #[inline]
    pub(crate) fn reset(&mut self) {
        self.buf.clear();
        self.labels.clear();
        self.fixups.clear();
    }

    /// Resolves all recorded `rel32` label fixups in place and returns a slice of the encoded bytes.
    pub(crate) fn finish_in_place(&mut self) -> Result<&[u8], &'static str> {
        for &fixup in &self.fixups {
            let Some(target) = self.labels[fixup.label.0] else {
                return Err("unbound x86_64 label");
            };
            let next_ip = fixup.disp_off + 4;
            let delta = (target as i128) - (next_ip as i128);
            let disp = match i32::try_from(delta) {
                Ok(v) => v,
                Err(_err) => return Err("x86_64 rel32 branch out of range"),
            };
            self.buf[fixup.disp_off..fixup.disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        self.fixups.clear();
        Ok(&self.buf)
    }

    #[inline]
    pub(crate) fn offset(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(crate) fn code(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    pub(crate) fn buf_mut(&mut self) -> &mut Vec<u8> {
        &mut self.buf
    }

    pub(crate) fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub(crate) fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.buf.len());
    }

    /// Resolves all recorded `rel32` label fixups and returns the encoded byte buffer.
    pub(crate) fn finish(mut self) -> Result<Vec<u8>, &'static str> {
        let _slice = self.finish_in_place()?;
        Ok(self.buf)
    }

    #[inline]
    pub(crate) fn emit_u8(&mut self, b: u8) {
        self.buf.push(b);
    }

    #[inline]
    pub(crate) fn emit_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    #[inline]
    pub(crate) fn emit_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub(crate) fn emit_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, r: u8, b: u8, force: bool) {
        let mut byte = 0x40u8;
        if w {
            byte |= 0x08;
        }
        if (r & 8) != 0 {
            byte |= 0x04;
        }
        if (b & 8) != 0 {
            byte |= 0x01;
        }
        if force || byte != 0x40 {
            self.emit_u8(byte);
        }
    }

    /// Emits `ModR/M` (+ `SIB` for `RSP`/`R12` + `disp8`/`disp32`) for `[base + disp]`.
    fn modrm_mem(&mut self, reg_field: u8, base: Reg, disp: i32) {
        let reg_lo = reg_field & 7;
        let base_lo = base.lo();
        let (mod_bits, disp_kind) = if disp == 0 && base_lo != 5 {
            (0b00u8, 0u8)
        } else if (-128..=127).contains(&disp) {
            (0b01u8, 1u8)
        } else {
            (0b10u8, 4u8)
        };
        self.emit_u8((mod_bits << 6) | (reg_lo << 3) | base_lo);
        if base_lo == 4 {
            // SIB: scale=0 (1), index=4 (none), base=4 (RSP/R12)
            self.emit_u8(0x24);
        }
        match disp_kind {
            0 => {}
            1 => self.emit_u8(disp as i8 as u8),
            _ => self.emit_u32(disp as u32),
        }
    }

    #[inline]
    fn modrm_rr(&mut self, reg_field: u8, rm: Reg) {
        self.emit_u8(0xC0 | ((reg_field & 7) << 3) | rm.lo());
    }

    // --- Stack / control flow ---

    pub(crate) fn push(&mut self, r: Reg) {
        self.rex(false, 0, r.raw(), false);
        self.emit_u8(0x50 + r.lo());
    }

    pub(crate) fn pop(&mut self, r: Reg) {
        self.rex(false, 0, r.raw(), false);
        self.emit_u8(0x58 + r.lo());
    }

    pub(crate) fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    pub(crate) fn nop_pad(&mut self, count: usize) -> usize {
        let start = self.buf.len();
        self.buf.resize(start + count, 0x90);
        start
    }

    pub(crate) fn jmp(&mut self, label: Label) {
        self.emit_u8(0xE9);
        let disp_off = self.buf.len();
        self.emit_u32(0);
        self.fixups.push(Fixup { disp_off, label });
    }

    pub(crate) fn jcc(&mut self, cc: Cc, label: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | (cc as u8));
        let disp_off = self.buf.len();
        self.emit_u32(0);
        self.fixups.push(Fixup { disp_off, label });
    }

    /// `call qword ptr [base + disp]`
    pub(crate) fn call_mem(&mut self, base: Reg, disp: i32) {
        self.rex(false, 0, base.raw(), false);
        self.emit_u8(0xFF);
        self.modrm_mem(2, base, disp);
    }

    // --- Moves & immediates ---

    pub(crate) fn mov_rr(&mut self, dst: Reg, src: Reg) {
        if dst == src {
            return;
        }
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x89);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn mov_ri64(&mut self, dst: Reg, imm: u64) {
        if imm == 0 {
            self.xor_r32(dst, dst);
        } else if imm <= u64::from(u32::MAX) {
            self.rex(false, 0, dst.raw(), false);
            self.emit_u8(0xB8 + dst.lo());
            self.emit_u32(imm as u32);
        } else {
            self.rex(true, 0, dst.raw(), false);
            self.emit_u8(0xB8 + dst.lo());
            self.emit_u64(imm);
        }
    }

    pub(crate) fn mov_ri32(&mut self, dst: Reg, imm: u32) {
        if imm == 0 {
            self.xor_r32(dst, dst);
        } else {
            self.rex(false, 0, dst.raw(), false);
            self.emit_u8(0xB8 + dst.lo());
            self.emit_u32(imm);
        }
    }

    /// Zero-extending load of `1`, `2`, `4`, or `8` bytes from `[base + disp]` into `dst`.
    pub(crate) fn load_u(&mut self, dst: Reg, base: Reg, disp: i32, size: u8) {
        match size {
            1 => {
                // movzx r32, byte ptr [base + disp] (zero-extends to 64-bit)
                self.rex(false, dst.raw(), base.raw(), false);
                self.emit_u8(0x0F);
                self.emit_u8(0xB6);
                self.modrm_mem(dst.raw(), base, disp);
            }
            2 => {
                // movzx r32, word ptr [base + disp]
                self.rex(false, dst.raw(), base.raw(), false);
                self.emit_u8(0x0F);
                self.emit_u8(0xB7);
                self.modrm_mem(dst.raw(), base, disp);
            }
            4 => {
                // mov r32, dword ptr [base + disp] (zero-extends to 64-bit)
                self.rex(false, dst.raw(), base.raw(), false);
                self.emit_u8(0x8B);
                self.modrm_mem(dst.raw(), base, disp);
            }
            _ => {
                // mov r64, qword ptr [base + disp]
                self.rex(true, dst.raw(), base.raw(), false);
                self.emit_u8(0x8B);
                self.modrm_mem(dst.raw(), base, disp);
            }
        }
    }

    /// Store of `1`, `2`, `4`, or `8` bytes from `src` to `[base + disp]`.
    pub(crate) fn store_u(&mut self, base: Reg, disp: i32, src: Reg, size: u8) {
        match size {
            1 => {
                // Force REX when encoding SPL/BPL/SIL/DIL or R8B..R15B.
                let force = src.raw() >= 4;
                self.rex(false, src.raw(), base.raw(), force);
                self.emit_u8(0x88);
                self.modrm_mem(src.raw(), base, disp);
            }
            2 => {
                self.emit_u8(0x66);
                self.rex(false, src.raw(), base.raw(), false);
                self.emit_u8(0x89);
                self.modrm_mem(src.raw(), base, disp);
            }
            4 => {
                self.rex(false, src.raw(), base.raw(), false);
                self.emit_u8(0x89);
                self.modrm_mem(src.raw(), base, disp);
            }
            _ => {
                self.rex(true, src.raw(), base.raw(), false);
                self.emit_u8(0x89);
                self.modrm_mem(src.raw(), base, disp);
            }
        }
    }

    /// `mov dword ptr [base + disp], imm32`
    pub(crate) fn store_m32_imm(&mut self, base: Reg, disp: i32, imm: u32) {
        self.rex(false, 0, base.raw(), false);
        self.emit_u8(0xC7);
        self.modrm_mem(0, base, disp);
        self.emit_u32(imm);
    }

    // --- 64-bit / 32-bit ALU ---

    pub(crate) fn xor_r32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.raw(), dst.raw(), false);
        self.emit_u8(0x31);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn add_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x01);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn sub_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x29);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn and_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x21);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn or_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x09);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn xor_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, src.raw(), dst.raw(), false);
        self.emit_u8(0x31);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn imul_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.raw(), src.raw(), false);
        self.emit_bytes(&[0x0F, 0xAF]);
        self.modrm_rr(dst.raw(), src);
    }

    pub(crate) fn cmp_rr(&mut self, lhs: Reg, rhs: Reg) {
        self.rex(true, rhs.raw(), lhs.raw(), false);
        self.emit_u8(0x39);
        self.modrm_rr(rhs.raw(), lhs);
    }

    pub(crate) fn test_rr(&mut self, a: Reg, b: Reg) {
        self.rex(true, b.raw(), a.raw(), false);
        self.emit_u8(0x85);
        self.modrm_rr(b.raw(), a);
    }

    pub(crate) fn test_r32(&mut self, a: Reg, b: Reg) {
        self.rex(false, b.raw(), a.raw(), false);
        self.emit_u8(0x85);
        self.modrm_rr(b.raw(), a);
    }

    pub(crate) fn neg_r(&mut self, r: Reg) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xF7);
        self.modrm_rr(3, r);
    }

    pub(crate) fn not_r(&mut self, r: Reg) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xF7);
        self.modrm_rr(2, r);
    }

    fn alu_r_imm32(&mut self, ext: u8, dst: Reg, imm: i32) {
        self.rex(true, 0, dst.raw(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.modrm_rr(ext, dst);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm_rr(ext, dst);
            self.emit_u32(imm as u32);
        }
    }

    pub(crate) fn add_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(0, dst, imm);
    }

    pub(crate) fn or_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(1, dst, imm);
    }

    pub(crate) fn xor_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(6, dst, imm);
    }

    pub(crate) fn add_r32_r32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.raw(), dst.raw(), false);
        self.emit_u8(0x01);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn cmp_r32_r32(&mut self, lhs: Reg, rhs: Reg) {
        self.rex(false, rhs.raw(), lhs.raw(), false);
        self.emit_u8(0x39);
        self.modrm_rr(rhs.raw(), lhs);
    }

    pub(crate) fn or_r32_r32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.raw(), dst.raw(), false);
        self.emit_u8(0x09);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn and_r32_r32(&mut self, dst: Reg, src: Reg) {
        self.rex(false, src.raw(), dst.raw(), false);
        self.emit_u8(0x21);
        self.modrm_rr(src.raw(), dst);
    }

    pub(crate) fn and_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(4, dst, imm);
    }

    pub(crate) fn sub_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(5, dst, imm);
    }

    pub(crate) fn cmp_ri(&mut self, dst: Reg, imm: i32) {
        self.alu_r_imm32(7, dst, imm);
    }

    /// `add/sub qword ptr [base + disp], imm32`
    fn alu_m64_imm32(&mut self, ext: u8, base: Reg, disp: i32, imm: i32) {
        self.rex(true, 0, base.raw(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.modrm_mem(ext, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm_mem(ext, base, disp);
            self.emit_u32(imm as u32);
        }
    }

    pub(crate) fn add_m64_imm(&mut self, base: Reg, disp: i32, imm: i32) {
        self.alu_m64_imm32(0, base, disp, imm);
    }

    pub(crate) fn sub_m64_imm(&mut self, base: Reg, disp: i32, imm: i32) {
        self.alu_m64_imm32(5, base, disp, imm);
    }

    pub(crate) fn cmp_m64_imm(&mut self, base: Reg, disp: i32, imm: i32) {
        self.alu_m64_imm32(7, base, disp, imm);
    }

    pub(crate) fn cmp_m32_imm(&mut self, base: Reg, disp: i32, imm: i32) {
        self.rex(false, 0, base.raw(), false);
        if (-128..=127).contains(&imm) {
            self.emit_u8(0x83);
            self.modrm_mem(7, base, disp);
            self.emit_u8(imm as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.modrm_mem(7, base, disp);
            self.emit_u32(imm as u32);
        }
    }

    /// `cmp qword ptr [base + disp], reg`
    pub(crate) fn cmp_m64_r(&mut self, base: Reg, disp: i32, reg: Reg) {
        self.rex(true, reg.raw(), base.raw(), false);
        self.emit_u8(0x39);
        self.modrm_mem(reg.raw(), base, disp);
    }

    // --- Shifts ---

    pub(crate) fn shl_cl(&mut self, r: Reg) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xD3);
        self.modrm_rr(4, r);
    }

    pub(crate) fn shr_cl(&mut self, r: Reg) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xD3);
        self.modrm_rr(5, r);
    }

    pub(crate) fn sar_cl(&mut self, r: Reg) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xD3);
        self.modrm_rr(7, r);
    }

    pub(crate) fn shl_imm(&mut self, r: Reg, imm: u8) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xC1);
        self.modrm_rr(4, r);
        self.emit_u8(imm);
    }

    pub(crate) fn shr_imm(&mut self, r: Reg, imm: u8) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xC1);
        self.modrm_rr(5, r);
        self.emit_u8(imm);
    }

    pub(crate) fn sar_imm(&mut self, r: Reg, imm: u8) {
        self.rex(true, 0, r.raw(), false);
        self.emit_u8(0xC1);
        self.modrm_rr(7, r);
        self.emit_u8(imm);
    }

    // --- Extensions & bit ops ---

    /// Zero-extends low `size` bytes of `r` in place (`1`, `2`, `4`, or `8`).
    pub(crate) fn zext_in_place(&mut self, r: Reg, size: u8) {
        match size {
            1 => {
                // movzx r32, r8
                let force = r.raw() >= 4;
                self.rex(false, r.raw(), r.raw(), force);
                self.emit_bytes(&[0x0F, 0xB6]);
                self.modrm_rr(r.raw(), r);
            }
            2 => {
                // movzx r32, r16
                self.rex(false, r.raw(), r.raw(), false);
                self.emit_bytes(&[0x0F, 0xB7]);
                self.modrm_rr(r.raw(), r);
            }
            4 => {
                // mov r32, r32 (clears upper 32 bits)
                self.rex(false, r.raw(), r.raw(), false);
                self.emit_u8(0x89);
                self.modrm_rr(r.raw(), r);
            }
            _ => {}
        }
    }

    /// Sign-extends low `size` bytes of `r` into 64-bit `r` in place.
    pub(crate) fn sext_in_place(&mut self, r: Reg, size: u8) {
        match size {
            1 => {
                // movsx r64, r8
                self.rex(true, r.raw(), r.raw(), true);
                self.emit_bytes(&[0x0F, 0xBE]);
                self.modrm_rr(r.raw(), r);
            }
            2 => {
                // movsx r64, r16
                self.rex(true, r.raw(), r.raw(), false);
                self.emit_bytes(&[0x0F, 0xBF]);
                self.modrm_rr(r.raw(), r);
            }
            4 => {
                // movsxd r64, r32
                self.rex(true, r.raw(), r.raw(), false);
                self.emit_u8(0x63);
                self.modrm_rr(r.raw(), r);
            }
            _ => {}
        }
    }

    /// `setcc dst8; movzx dst32, dst8`
    pub(crate) fn setcc_zext(&mut self, cc: Cc, dst: Reg) {
        let force = dst.raw() >= 4;
        self.rex(false, 0, dst.raw(), force);
        self.emit_bytes(&[0x0F, 0x90 | (cc as u8)]);
        self.modrm_rr(0, dst);
        self.zext_in_place(dst, 1);
    }

    /// `bsr dst64, src64`
    pub(crate) fn bsr_rr(&mut self, dst: Reg, src: Reg) {
        self.rex(true, dst.raw(), src.raw(), false);
        self.emit_bytes(&[0x0F, 0xBD]);
        self.modrm_rr(dst.raw(), src);
    }

    /// `popcnt dst64, src64` (caller must verify `is_x86_feature_detected!("popcnt")`).
    pub(crate) fn popcnt_rr(&mut self, dst: Reg, src: Reg) {
        self.emit_u8(0xF3);
        self.rex(true, dst.raw(), src.raw(), false);
        self.emit_bytes(&[0x0F, 0xB8]);
        self.modrm_rr(dst.raw(), src);
    }

    /// `cqo` (sign-extend `rax` into `rdx:rax`).
    pub(crate) fn cqo(&mut self) {
        self.emit_bytes(&[0x48, 0x99]);
    }

    /// `mul r64` (unsigned multiply `rdx:rax = rax * src`).
    pub(crate) fn mul_r(&mut self, src: Reg) {
        self.rex(true, 0, src.raw(), false);
        self.emit_u8(0xF7);
        self.modrm_rr(4, src);
    }

    /// `div r64` (unsigned divide `rdx:rax` by `src`).
    pub(crate) fn div_r(&mut self, src: Reg) {
        self.rex(true, 0, src.raw(), false);
        self.emit_u8(0xF7);
        self.modrm_rr(6, src);
    }

    /// `idiv r64` (signed divide `rdx:rax` by `src`).
    pub(crate) fn idiv_r(&mut self, src: Reg) {
        self.rex(true, 0, src.raw(), false);
        self.emit_u8(0xF7);
        self.modrm_rr(7, src);
    }

    /// `jmp r64` (indirect tail jump through register, e.g. hook trampoline).
    pub(crate) fn jmp_r(&mut self, r: Reg) {
        self.rex(false, 0, r.raw(), false);
        self.emit_u8(0xFF);
        self.modrm_rr(4, r);
    }
}
