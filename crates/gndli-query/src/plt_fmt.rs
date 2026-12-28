//! ABI register/stack helpers and bounded pure-Rust C string/printf/integer routines
//! shared by [`crate::plt_stubs::PltStubHandler`] and [`crate::promote`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, Varnode};
use gndli_decomp::AbiInfo;
use gndli_emu::{
    AsanLite, EmuExit, Emulator, MemAccessFault, PagePerm, SanitizerKind, SoftMmu, Value,
    validate_width,
};
use gndli_sleigh::{CompiledIsa, ContextFieldDef, IsaInfo};
use serde::{Deserialize, Serialize};

/// Default `AsanLite` heap base/size matching `gndli_emu::Emulator`.
pub(crate) const ASAN_HEAP_BASE: u64 = 0x6000_0000;
pub(crate) const ASAN_HEAP_SIZE: u64 = 0x0400_0000;
/// Maximum bytes buffered in [`PltTrace::stdout`].
pub(crate) const MAX_STDOUT_BYTES: usize = 65_536;
/// Maximum bytes copied/formatted in a single stub call (keeps RSS strictly bounded).
pub(crate) const MAX_COPY_BYTES: usize = 8_192;

/// Single intercepted PLT/GOT call event recorded for [`crate::promote::SinkOracle`] inspection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PltCallEvent {
    /// Canonical normalized callee name (e.g. `"memcpy"`, `"printf"`, `"system"`).
    pub callee: String,
    /// Raw symbol name prior to normalization (e.g. `"__printf_chk@GLIBC_2.3.4"`).
    pub raw_callee: String,
    /// `true` when the raw symbol is a `_FORTIFY_SOURCE` `__*_chk` wrapper.
    pub is_fortified: bool,
    /// Intercepted stub/breakpoint address.
    pub addr: Address,
    /// Caller return address observed at stub entry.
    pub ret_addr: Address,
    /// First six integer/pointer argument values read per target ABI.
    pub args: Vec<u64>,
    /// Decoded C-string arguments indexed by argument position.
    pub str_args: BTreeMap<usize, String>,
    /// Optional stack-buffer bound (bytes) when `args[0]` targets the active stack frame.
    pub stack_slot_hint: Option<u64>,
}

/// String comparison observed inside `strcmp`/`strncmp` (used for generic CmpLog feedback).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CmpEvent {
    /// Callee name (`"strcmp"` or `"strncmp"`).
    pub callee: String,
    /// First compared string.
    pub lhs: String,
    /// Second compared string.
    pub rhs: String,
    /// Optional length cap (for `strncmp`).
    pub limit: Option<usize>,
}

/// Concrete integer arithmetic wraparound observed during promotion probing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverflowEvent {
    /// Instruction address where wraparound occurred.
    pub addr: Address,
    /// Operation tag (`"mul"`, `"add"`, or `"shl"`).
    pub op: String,
    /// Result bit-width (`8`, `16`, `32`, or `64`).
    pub width_bits: u16,
    /// Left unsigned operand.
    pub lhs: u128,
    /// Right unsigned operand.
    pub rhs: u128,
    /// Exact widened unsigned result.
    pub full: u128,
    /// Truncated `width_bits` unsigned result.
    pub truncated: u128,
}

/// Deterministic trace collected during one emulated probe under [`crate::plt_stubs::PltStubHandler`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PltTrace {
    /// Ordered intercepted PLT/GOT call events.
    pub events: Vec<PltCallEvent>,
    /// Ordered string comparison events (`strcmp`/`strncmp`).
    pub cmp_events: Vec<CmpEvent>,
    /// `getenv` keys queried by the guest that were absent from the virtual environment.
    pub missing_env_keys: BTreeSet<String>,
    /// Captured virtual `printf`/`fprintf`/`puts` output bytes (capped at 64 KiB).
    pub stdout: Vec<u8>,
    /// Concrete arithmetic overflow events observed during execution.
    pub overflows: Vec<OverflowEvent>,
    /// Concrete values returned by `strtoul`/`strtol`/`atoi`/`atol`.
    pub parsed_ints: Vec<u64>,
    /// Half-open `[start, end)` guest memory ranges holding attacker-controlled input data.
    pub tainted_ranges: Vec<(u64, u64)>,
    /// Half-open `[start, end)` guest memory ranges mapped `READ && !WRITE` (`.rodata`/`.text`).
    pub readonly_ranges: Vec<(u64, u64)>,
    /// Optional sanitizer trap observed during execution (including `AsanDoubleFree` in `free`).
    pub sanitizer_trap: Option<(SanitizerKind, u64, String)>,
}

impl PltTrace {
    /// Mark `[start, start + len)` as attacker-controlled (tainted) guest memory.
    pub fn mark_tainted(&mut self, start: u64, len: u64) {
        if start == 0 || len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        if self.tainted_ranges.len() < 1_024 && !self.tainted_ranges.contains(&(start, end)) {
            self.tainted_ranges.push((start, end));
        }
    }

    /// Return `true` if `addr` lies inside any tracked tainted range.
    #[must_use]
    pub fn is_tainted(&self, addr: u64) -> bool {
        self.tainted_ranges
            .iter()
            .any(|&(s, e)| addr >= s && addr < e)
    }

    /// Return `true` if `addr` lies inside any `READ && !WRITE` image segment.
    #[must_use]
    pub fn is_readonly(&self, addr: u64) -> bool {
        self.readonly_ranges
            .iter()
            .any(|&(s, e)| addr >= s && addr < e)
    }

    /// Append output bytes up to [`MAX_STDOUT_BYTES`].
    pub(crate) fn push_stdout(&mut self, data: &[u8]) {
        let avail = MAX_STDOUT_BYTES.saturating_sub(self.stdout.len());
        if avail > 0 {
            self.stdout
                .extend_from_slice(&data[..data.len().min(avail)]);
        }
    }
}

/// Return the format-string argument index for a `printf`-family callee.
#[must_use]
pub fn format_arg_index(callee: &str, is_fortified: bool) -> Option<usize> {
    match (callee, is_fortified) {
        ("printf" | "vprintf", false) => Some(0),
        ("printf" | "vprintf", true) => Some(1),
        ("fprintf" | "vfprintf" | "dprintf" | "syslog", false) => Some(1),
        ("fprintf" | "vfprintf" | "dprintf" | "syslog", true) => Some(2),
        ("sprintf" | "vsprintf", false) => Some(1),
        ("sprintf" | "vsprintf", true) => Some(3),
        ("snprintf" | "vsnprintf", false) => Some(2),
        ("snprintf" | "vsnprintf", true) => Some(4),
        _ => None,
    }
}

/// Resolved calling-convention varnodes derived from `CompiledIsa` `.cspec` via [`AbiInfo`].
#[derive(Clone, Debug)]
pub struct StubAbi {
    /// Target architecture.
    pub arch: ArchId,
    /// Guest byte order.
    pub endianness: Endianness,
    /// Pointer width in bytes (`4` or `8`).
    pub ptr_bytes: u32,
    /// Default RAM address space.
    pub default_space: AddressSpaceId,
    /// Ordered integer/pointer argument registers.
    pub arg_vns: Vec<Varnode>,
    /// Primary integer return register.
    pub ret_vn: Option<Varnode>,
    /// Stack pointer register.
    pub sp_vn: Option<Varnode>,
    /// Frame pointer register (if present).
    pub fp_vn: Option<Varnode>,
    /// Link/return-address register (for RISC/ARM ISAs; `None` on stack-return x86).
    pub lr_vn: Option<Varnode>,
    /// Stack pointer shift on call entry (`8` on `x86_64`, `4` on `x86`, `0` on RISC).
    pub stack_shift: u64,
    /// Optional ARM/Thumb mode context field (`TMode`).
    tmode_field: Option<ContextFieldDef>,
}

fn find_reg_ci(info: &IsaInfo, name: &str) -> Option<Varnode> {
    if let Some(vn) = info.registers.varnode_by_name(name) {
        return Some(vn);
    }
    let space = info.register_space;
    info.registers
        .all()
        .iter()
        .find(|r| r.name.eq_ignore_ascii_case(name))
        .map(|r| r.varnode(space))
}

impl StubAbi {
    /// Build a [`StubAbi`] from `isa`'s `.cspec` calling convention.
    #[must_use]
    pub fn from_isa(isa: &CompiledIsa) -> Self {
        let info = isa.info();
        let abi = AbiInfo::from_isa(isa, None);
        let ptr_bytes = u32::from(abi.ptr_bits).div_ceil(8).clamp(4, 8);
        let arg_vns = abi
            .int_arg_regs
            .iter()
            .filter_map(|n| find_reg_ci(info, n))
            .collect();
        let ret_vn = abi.int_ret_regs.iter().find_map(|n| find_reg_ci(info, n));
        let sp_vn = abi
            .stack_pointer
            .as_deref()
            .and_then(|n| find_reg_ci(info, n));
        let fp_vn = abi
            .frame_pointer
            .as_deref()
            .and_then(|n| find_reg_ci(info, n));
        let lr_vn = abi
            .return_addr_reg
            .as_deref()
            .and_then(|n| find_reg_ci(info, n));
        let stack_shift = if abi.stack_shift > 0 {
            abi.stack_shift as u64
        } else if lr_vn.is_none() {
            u64::from(ptr_bytes)
        } else {
            0
        };
        Self {
            arch: info.arch,
            endianness: info.endian,
            ptr_bytes,
            default_space: info.default_space,
            arg_vns,
            ret_vn,
            sp_vn,
            fp_vn,
            lr_vn,
            stack_shift,
            tmode_field: info.context_field("TMode").cloned(),
        }
    }

    fn read_vn(&self, emu: &Emulator, vn: Varnode) -> u64 {
        let mask = self.ptr_mask();
        match emu.cpu().read_varnode(vn) {
            Ok(v) => (v.as_u128() as u64) & mask,
            Err(_err) => 0,
        }
    }

    fn write_vn(&self, emu: &mut Emulator, vn: Varnode, val: u64) {
        if let Ok(len) = validate_width(vn.size as usize) {
            let _wr = emu
                .cpu_mut()
                .write_varnode(vn, &Value::from_u128(u128::from(val), len));
        }
    }

    /// Bitmask corresponding to `ptr_bytes` (`u32::MAX` or `u64::MAX`).
    #[must_use]
    pub const fn ptr_mask(&self) -> u64 {
        if self.ptr_bytes <= 4 {
            u32::MAX as u64
        } else {
            u64::MAX
        }
    }

    /// Read integer/pointer argument `idx` (from register or incoming stack frame).
    #[must_use]
    pub fn read_arg(&self, emu: &Emulator, idx: usize) -> u64 {
        if let Some(&vn) = self.arg_vns.get(idx) {
            return self.read_vn(emu, vn);
        }
        let sp = self.read_sp(emu);
        let slot = (idx - self.arg_vns.len()) as u64;
        let off = sp
            .wrapping_add(self.stack_shift)
            .wrapping_add(slot.wrapping_mul(u64::from(self.ptr_bytes)));
        self.read_ptr(emu, Address::new(self.default_space, off))
            .unwrap_or(0)
    }

    /// Write integer/pointer argument `idx` into its ABI register (or caller stack slot).
    pub fn write_arg(&self, emu: &mut Emulator, idx: usize, val: u64) {
        if let Some(&vn) = self.arg_vns.get(idx) {
            self.write_vn(emu, vn, val);
            return;
        }
        let sp = self.read_sp(emu);
        let slot = (idx - self.arg_vns.len()) as u64;
        let off = sp
            .wrapping_add(self.stack_shift)
            .wrapping_add(slot.wrapping_mul(u64::from(self.ptr_bytes)));
        let _wr = self.write_ptr(emu, Address::new(self.default_space, off), val);
    }

    /// Read the primary integer return register.
    #[must_use]
    pub fn read_ret(&self, emu: &Emulator) -> u64 {
        self.ret_vn.map_or(0, |vn| self.read_vn(emu, vn))
    }

    /// Write the primary integer return register.
    pub fn write_ret(&self, emu: &mut Emulator, val: u64) {
        if let Some(vn) = self.ret_vn {
            self.write_vn(emu, vn, val);
        }
    }

    /// Read the stack pointer register.
    #[must_use]
    pub fn read_sp(&self, emu: &Emulator) -> u64 {
        self.sp_vn.map_or(0, |vn| self.read_vn(emu, vn))
    }

    /// Write the stack pointer register.
    pub fn write_sp(&self, emu: &mut Emulator, val: u64) {
        if let Some(vn) = self.sp_vn {
            self.write_vn(emu, vn, val);
        }
    }

    /// Read the frame pointer register, if present.
    #[must_use]
    pub fn read_fp(&self, emu: &Emulator) -> Option<u64> {
        self.fp_vn.map(|vn| self.read_vn(emu, vn))
    }

    /// Encode a pointer-sized integer into `buf[..ptr_bytes]`.
    #[must_use]
    pub fn encode_ptr(&self, val: u64) -> Vec<u8> {
        match (self.ptr_bytes, self.endianness) {
            (4, Endianness::Little) => (val as u32).to_le_bytes().to_vec(),
            (4, Endianness::Big) => (val as u32).to_be_bytes().to_vec(),
            (_, Endianness::Little) => val.to_le_bytes().to_vec(),
            (_, Endianness::Big) => val.to_be_bytes().to_vec(),
        }
    }

    /// Read a pointer-sized integer from guest memory (read-only).
    #[must_use]
    pub fn read_ptr(&self, emu: &Emulator, addr: Address) -> Option<u64> {
        let mut buf = [0u8; 8];
        let n = self.ptr_bytes as usize;
        if emu.mmu().read_bytes_ro(addr, &mut buf[..n]).is_err() {
            return None;
        }
        let v = match (n, self.endianness) {
            (4, Endianness::Little) => {
                u64::from(u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]))
            }
            (4, Endianness::Big) => u64::from(u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])),
            (_, Endianness::Little) => u64::from_le_bytes(buf),
            (_, Endianness::Big) => u64::from_be_bytes(buf),
        };
        Some(v)
    }

    /// Write a pointer-sized integer to guest memory (raw host write, marking initialized).
    pub fn write_ptr(&self, emu: &mut Emulator, addr: Address, val: u64) -> Result<(), EmuExit> {
        let bytes = self.encode_ptr(val);
        emu.mmu_mut()
            .write_bytes_raw(addr, &bytes, true)
            .map_err(gndli_emu::MemAccessFault::into_emu_exit)
    }

    /// Prepare registers and stack to invoke `entry` returning to `ret_sentinel`.
    /// Returns the resulting `entry_sp` (on x86/x86_64, `[entry_sp] == ret_sentinel`).
    pub fn setup_call(
        &self,
        emu: &mut Emulator,
        entry: Address,
        stack_top: u64,
        ret_sentinel: u64,
    ) -> Result<u64, EmuExit> {
        let entry_sp = if let Some(lr) = self.lr_vn {
            self.write_vn(emu, lr, ret_sentinel);
            self.write_sp(emu, stack_top);
            stack_top
        } else {
            let sp = stack_top.wrapping_sub(u64::from(self.ptr_bytes));
            self.write_ptr(emu, Address::new(self.default_space, sp), ret_sentinel)?;
            self.write_sp(emu, sp);
            sp
        };
        if matches!(self.arch, ArchId::Arm | ArchId::Thumb) {
            let is_thumb = (entry.offset & 1) != 0;
            if let Some(ref field) = self.tmode_field {
                let mut ctx = emu.context();
                let _st = ctx.set(field, u64::from(is_thumb));
                emu.set_context(ctx);
            }
            emu.set_pc(Address::new(entry.space, entry.offset & !1));
        } else {
            emu.set_pc(entry);
        }
        Ok(entry_sp)
    }

    /// Peek the caller return address without mutating CPU/stack state.
    #[must_use]
    pub fn peek_ret_addr(&self, emu: &Emulator) -> Address {
        let raw = if let Some(lr) = self.lr_vn {
            self.read_vn(emu, lr)
        } else {
            let sp = self.read_sp(emu);
            self.read_ptr(emu, Address::new(self.default_space, sp))
                .unwrap_or(0)
        };
        let off = if matches!(self.arch, ArchId::Arm | ArchId::Thumb) {
            raw & !1
        } else {
            raw
        };
        Address::new(self.default_space, off)
    }

    /// Perform an ABI return from a stubbed function (works for both direct calls and tail calls).
    pub fn return_to_caller(&self, emu: &mut Emulator) -> Result<Address, EmuExit> {
        let raw = if let Some(lr) = self.lr_vn {
            self.read_vn(emu, lr)
        } else {
            let sp = self.read_sp(emu);
            let ret = self
                .read_ptr(emu, Address::new(self.default_space, sp))
                .ok_or(EmuExit::MemFault {
                    addr: Address::new(self.default_space, sp),
                    kind: gndli_emu::MemFaultKind::Unmapped,
                })?;
            self.write_sp(emu, sp.wrapping_add(u64::from(self.ptr_bytes)));
            ret
        };
        let target = if matches!(self.arch, ArchId::Arm | ArchId::Thumb) {
            let is_thumb = (raw & 1) != 0;
            if let Some(ref field) = self.tmode_field {
                let mut ctx = emu.context();
                let _st = ctx.set(field, u64::from(is_thumb));
                emu.set_context(ctx);
            }
            Address::new(self.default_space, raw & !1)
        } else {
            Address::new(self.default_space, raw)
        };
        if emu.config().sanitizers.shadow_call_stack && !emu.shadow_stack().is_empty() {
            let cur_pc = emu.pc();
            let _chk = emu.shadow_stack_mut().pop_and_check(cur_pc, target);
        }
        emu.set_pc(target);
        Ok(target)
    }

    /// Benign single-instruction NOP bytes used to back synthetic trampoline pages.
    #[must_use]
    pub const fn nop_bytes(&self) -> &'static [u8] {
        match self.arch {
            ArchId::X86 | ArchId::X86_64 => &[0x90],
            ArchId::Aarch64 => &[0x1f, 0x20, 0x03, 0xd5],
            ArchId::Riscv32 | ArchId::Riscv64 => &[0x13, 0x00, 0x00, 0x00],
            ArchId::Arm => &[0x00, 0xf0, 0x20, 0xe3],
            ArchId::Thumb => &[0x00, 0xbf],
            _ => &[0x00, 0x00, 0x00, 0x00],
        }
    }
}

/// Ensure the 4 KiB page containing `addr` is mapped with `perm`.
pub(crate) fn ensure_page_mapped(
    emu: &mut Emulator,
    addr: Address,
    len: u64,
    perm: PagePerm,
) -> Result<(), EmuExit> {
    if len == 0 {
        return Ok(());
    }
    let start = addr.offset & !0xfff;
    let end = addr.offset.saturating_add(len).saturating_add(0xfff) & !0xfff;
    let mut cur = start;
    while cur < end {
        let p_addr = Address::new(addr.space, cur);
        let mut probe = [0u8; 1];
        if emu.mmu().read_bytes_ro(p_addr, &mut probe).is_err() {
            emu.mmu_mut()
                .map_range(p_addr, 0x1000, perm)
                .map_err(gndli_emu::MemAccessFault::into_emu_exit)?;
        }
        cur = cur.saturating_add(0x1000);
    }
    Ok(())
}

/// Read up to `max_len` bytes of a NUL-terminated C string from guest memory (read-only).
#[must_use]
pub(crate) fn read_c_string(
    emu: &Emulator,
    space: AddressSpaceId,
    ptr: u64,
    max_len: usize,
) -> Option<Vec<u8>> {
    if ptr == 0 {
        return None;
    }
    let mut out = Vec::new();
    let mut chunk = [0u8; 64];
    let mut off = 0usize;
    while off < max_len {
        let want = (max_len - off).min(chunk.len());
        let a = Address::new(space, ptr.wrapping_add(off as u64));
        if emu.mmu().read_bytes_ro(a, &mut chunk[..want]).is_err() {
            // Fall back to byte-by-byte at page boundary.
            for i in 0..want {
                let ba = Address::new(space, ptr.wrapping_add((off + i) as u64));
                let mut b = [0u8; 1];
                if emu.mmu().read_bytes_ro(ba, &mut b).is_err() {
                    return if out.is_empty() { None } else { Some(out) };
                }
                if b[0] == 0 {
                    return Some(out);
                }
                out.push(b[0]);
            }
            return Some(out);
        }
        for &b in &chunk[..want] {
            if b == 0 {
                return Some(out);
            }
            out.push(b);
        }
        off += want;
    }
    Some(out)
}

/// Bounded pure-Rust `printf`-family formatter returning `(formatted, string_arg_ptrs)`.
#[must_use]
pub(crate) fn format_printf(
    abi: &StubAbi,
    emu: &Emulator,
    fmt: &str,
    first_vararg: usize,
    max_out: usize,
) -> (String, Vec<u64>) {
    let bytes = fmt.as_bytes();
    let mut out = String::new();
    let mut str_ptrs = Vec::new();
    let mut i = 0usize;
    let mut arg_idx = first_vararg;
    while i < bytes.len() && out.len() < max_out {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            out.push('%');
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut zero_pad = false;
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            if bytes[i] == b'0' {
                zero_pad = true;
            }
            i += 1;
        }
        let mut width = 0usize;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            width = width
                .saturating_mul(10)
                .saturating_add(usize::from(bytes[i] - b'0'));
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        let mut is_long = false;
        while i < bytes.len() && matches!(bytes[i], b'l' | b'h' | b'z' | b'j' | b't') {
            if matches!(bytes[i], b'l' | b'z' | b'j' | b't') {
                is_long = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let val = abi.read_arg(emu, arg_idx);
        arg_idx += 1;
        let piece = match spec {
            b's' => {
                str_ptrs.push(val);
                read_c_string(emu, abi.default_space, val, max_out).map_or_else(
                    || "(null)".to_string(),
                    |b| String::from_utf8_lossy(&b).into_owned(),
                )
            }
            b'c' => ((val as u8) as char).to_string(),
            b'd' | b'i' => {
                let s = if is_long {
                    val as i64
                } else {
                    i64::from(val as i32)
                };
                fmt_padded(&s.to_string(), width.min(32), zero_pad)
            }
            b'u' => {
                let u = if is_long { val } else { u64::from(val as u32) };
                fmt_padded(&u.to_string(), width.min(32), zero_pad)
            }
            b'x' => {
                let u = if is_long { val } else { u64::from(val as u32) };
                fmt_padded(&format!("{u:x}"), width.min(32), zero_pad)
            }
            b'X' => {
                let u = if is_long { val } else { u64::from(val as u32) };
                fmt_padded(&format!("{u:X}"), width.min(32), zero_pad)
            }
            b'p' => format!("{val:#x}"),
            b'o' => {
                let u = if is_long { val } else { u64::from(val as u32) };
                fmt_padded(&format!("{u:o}"), width.min(32), zero_pad)
            }
            b'n' => String::new(),
            other => format!("%{}", other as char),
        };
        let avail = max_out.saturating_sub(out.len());
        out.push_str(&piece.chars().take(avail).collect::<String>());
    }
    (out, str_ptrs)
}

fn fmt_padded(s: &str, width: usize, zero_pad: bool) -> String {
    if s.len() >= width {
        return s.to_string();
    }
    let pad = if zero_pad { '0' } else { ' ' };
    let mut out = String::with_capacity(width);
    for _ in 0..(width - s.len()) {
        out.push(pad);
    }
    out.push_str(s);
    out
}

/// Pure-Rust C `strtoul`/`strtol` parser returning `(value, bytes_consumed)`.
#[must_use]
pub(crate) fn parse_c_int(bytes: &[u8], base: u32, signed: bool) -> (u64, usize) {
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < bytes.len() {
        if bytes[i] == b'-' {
            neg = true;
            i += 1;
        } else if bytes[i] == b'+' {
            i += 1;
        }
    }
    let radix = if base == 0 {
        if i + 1 < bytes.len() && bytes[i] == b'0' && matches!(bytes[i + 1], b'x' | b'X') {
            i += 2;
            16
        } else if i < bytes.len() && bytes[i] == b'0' {
            8
        } else {
            10
        }
    } else if (2..=36).contains(&base) {
        if base == 16
            && i + 1 < bytes.len()
            && bytes[i] == b'0'
            && matches!(bytes[i + 1], b'x' | b'X')
        {
            i += 2;
        }
        base
    } else {
        return (0, 0);
    };
    let mut acc = 0u64;
    let mut any = false;
    while i < bytes.len() {
        let Some(d) = (bytes[i] as char).to_digit(radix) else {
            break;
        };
        any = true;
        acc = acc
            .saturating_mul(u64::from(radix))
            .saturating_add(u64::from(d));
        i += 1;
    }
    if !any {
        return (0, 0);
    }
    let val = if neg {
        if signed {
            (acc as i64).wrapping_neg() as u64
        } else {
            acc.wrapping_neg()
        }
    } else {
        acc
    };
    (val, i)
}

pub(crate) fn exec_memset(abi: &StubAbi, emu: &mut Emulator, dst: u64, byte: u8, n: u64) -> u64 {
    let len = (n as usize).min(MAX_COPY_BYTES);
    if len > 0 && dst != 0 {
        let _wr = emu
            .mmu_mut()
            .write_bytes(Address::new(abi.default_space, dst), &vec![byte; len]);
    }
    dst
}

pub(crate) fn exec_strcpy(
    abi: &StubAbi,
    emu: &mut Emulator,
    trace: &mut PltTrace,
    dst: u64,
    src: u64,
    limit: Option<u64>,
) -> u64 {
    let space = abi.default_space;
    let max_n = limit.map_or(MAX_COPY_BYTES, |l| (l as usize).min(MAX_COPY_BYTES));
    let mut out = read_c_string(emu, space, src, max_n).unwrap_or_default();
    if let Some(lim) = limit {
        let cap = (lim as usize).min(MAX_COPY_BYTES);
        out.truncate(cap);
        if out.len() < cap {
            out.resize(cap, 0);
        }
    } else {
        out.push(0);
    }
    if dst != 0 && !out.is_empty() {
        let _wr = emu.mmu_mut().write_bytes(Address::new(space, dst), &out);
        if trace.is_tainted(src) {
            trace.mark_tainted(dst, out.len() as u64);
        }
    }
    dst
}

pub(crate) fn exec_strcmp(
    abi: &StubAbi,
    emu: &Emulator,
    trace: &mut PltTrace,
    a: u64,
    b: u64,
    limit: Option<u64>,
    str_args: &mut BTreeMap<usize, String>,
) -> u64 {
    let cap = limit.map_or(MAX_COPY_BYTES, |l| (l as usize).min(MAX_COPY_BYTES));
    let sa = read_c_string(emu, abi.default_space, a, cap).unwrap_or_default();
    let sb = read_c_string(emu, abi.default_space, b, cap).unwrap_or_default();
    let la = String::from_utf8_lossy(&sa).into_owned();
    let lb = String::from_utf8_lossy(&sb).into_owned();
    str_args.insert(0, la.clone());
    str_args.insert(1, lb.clone());
    if trace.cmp_events.len() < 1_024 {
        trace.cmp_events.push(CmpEvent {
            callee: if limit.is_some() { "strncmp" } else { "strcmp" }.to_string(),
            lhs: la,
            rhs: lb,
            limit: limit.map(|l| l as usize),
        });
    }
    match sa.cmp(&sb) {
        core::cmp::Ordering::Less => (-1i64) as u64,
        core::cmp::Ordering::Equal => 0,
        core::cmp::Ordering::Greater => 1,
    }
}

pub(crate) fn exec_strchr(abi: &StubAbi, emu: &Emulator, s: u64, needle: u8) -> u64 {
    let Some(bytes) = read_c_string(emu, abi.default_space, s, MAX_COPY_BYTES) else {
        return 0;
    };
    if needle == 0 {
        return s.wrapping_add(bytes.len() as u64);
    }
    bytes
        .iter()
        .position(|&b| b == needle)
        .map_or(0, |i| s.wrapping_add(i as u64))
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal stub dispatch helper
pub(crate) fn exec_strtoint(
    abi: &StubAbi,
    emu: &mut Emulator,
    trace: &mut PltTrace,
    s: u64,
    endptr: u64,
    base: u32,
    signed: bool,
    str_args: &mut BTreeMap<usize, String>,
) -> u64 {
    let bytes = read_c_string(emu, abi.default_space, s, 256).unwrap_or_default();
    str_args.insert(0, String::from_utf8_lossy(&bytes).into_owned());
    let (val, consumed) = parse_c_int(&bytes, base, signed);
    if endptr != 0 {
        let _wr = abi.write_ptr(
            emu,
            Address::new(abi.default_space, endptr),
            s.wrapping_add(consumed as u64),
        );
    }
    if trace.parsed_ints.len() < 256 {
        trace.parsed_ints.push(val);
    }
    val
}

pub(crate) fn exec_printf_family(
    abi: &StubAbi,
    emu: &mut Emulator,
    trace: &mut PltTrace,
    callee: &str,
    is_fortified: bool,
    args: &[u64],
    str_args: &mut BTreeMap<usize, String>,
) -> u64 {
    let fmt_idx = format_arg_index(callee, is_fortified).unwrap_or(0);
    let fmt_ptr = *args.get(fmt_idx).unwrap_or(&0);
    let fmt_bytes =
        read_c_string(emu, abi.default_space, fmt_ptr, MAX_COPY_BYTES).unwrap_or_default();
    let fmt_str = String::from_utf8_lossy(&fmt_bytes).into_owned();
    str_args.insert(fmt_idx, fmt_str.clone());
    let (rendered, s_ptrs) = if callee.starts_with('v') {
        (fmt_str, Vec::new())
    } else {
        format_printf(abi, emu, &fmt_str, fmt_idx + 1, MAX_COPY_BYTES)
    };
    let tainted = trace.is_tainted(fmt_ptr) || s_ptrs.iter().any(|&p| trace.is_tainted(p));
    match callee {
        "snprintf" | "vsnprintf" | "sprintf" | "vsprintf" => {
            let dst = args[0];
            let cap = if callee.contains('n') {
                (args[1] as usize).min(MAX_COPY_BYTES)
            } else {
                rendered.len().saturating_add(1).min(MAX_COPY_BYTES)
            };
            if dst != 0 && cap > 0 {
                let take = rendered.len().min(cap - 1);
                let mut buf = rendered.as_bytes()[..take].to_vec();
                buf.push(0);
                let _wr = emu
                    .mmu_mut()
                    .write_bytes(Address::new(abi.default_space, dst), &buf);
                if tainted {
                    trace.mark_tainted(dst, buf.len() as u64);
                }
            }
            if !callee.contains('n') {
                str_args.insert(0, rendered.clone());
            }
        }
        _ => trace.push_stdout(rendered.as_bytes()),
    }
    rendered.len() as u64
}

pub(crate) fn with_asan<T>(
    space: AddressSpaceId,
    emu: &mut Emulator,
    f: impl FnOnce(&mut AsanLite, &mut SoftMmu) -> T,
) -> T {
    if emu.asan_mut().is_none() {
        emu.set_asan(Some(AsanLite::new(
            space,
            ASAN_HEAP_BASE,
            ASAN_HEAP_SIZE,
            16,
            256,
        )));
    }
    let dummy = AsanLite::new(space, 0, 0, 8, 1);
    let mut asan = match emu.asan_mut() {
        Some(slot) => core::mem::replace(slot, dummy),
        None => dummy,
    };
    let res = f(&mut asan, emu.mmu_mut());
    emu.set_asan(Some(asan));
    res
}

pub(crate) fn exec_memcpy(
    abi: &StubAbi,
    emu: &mut Emulator,
    trace: &mut PltTrace,
    dst: u64,
    src: u64,
    n: u64,
) -> Result<u64, EmuExit> {
    let len = (n as usize).min(MAX_COPY_BYTES);
    if len == 0 || dst == 0 || src == 0 {
        return Ok(dst);
    }
    let space = abi.default_space;
    let mut buf = vec![0u8; len];
    let mut copied = len;
    if emu
        .mmu()
        .read_bytes_ro(Address::new(space, src), &mut buf)
        .is_err()
    {
        copied = 0;
        for (i, slot) in buf.iter_mut().enumerate() {
            let mut b = [0u8; 1];
            if emu
                .mmu()
                .read_bytes_ro(Address::new(space, src.wrapping_add(i as u64)), &mut b)
                .is_err()
            {
                break;
            }
            *slot = b[0];
            copied += 1;
        }
    }
    if copied > 0 {
        if let Err(fault) = emu
            .mmu_mut()
            .write_bytes(Address::new(space, dst), &buf[..copied])
        {
            let faddr = match fault {
                MemAccessFault::Fault { addr, .. } | MemAccessFault::Watchpoint { addr, .. } => {
                    addr
                }
            };
            if let Some((kind, detail)) = with_asan(space, emu, |a, _| a.classify_fault(faddr)) {
                trace.sanitizer_trap = Some((kind, faddr.offset, detail.clone()));
                return Err(EmuExit::SanitizerTrap {
                    kind,
                    addr: faddr,
                    detail,
                });
            }
        }
        if trace.is_tainted(src) {
            trace.mark_tainted(dst, copied as u64);
        }
    }
    Ok(dst)
}

pub(crate) fn exec_getenv(
    space: AddressSpaceId,
    emu: &mut Emulator,
    env: &BTreeMap<String, String>,
    env_ptrs: &mut BTreeMap<String, u64>,
    env_cursor: &mut u64,
    trace: &mut PltTrace,
    key: Option<&str>,
) -> Result<u64, EmuExit> {
    let Some(k) = key else {
        return Ok(0);
    };
    let Some(val) = env.get(k) else {
        if trace.missing_env_keys.len() < 128 {
            trace.missing_env_keys.insert(k.to_string());
        }
        return Ok(0);
    };
    if let Some(&ptr) = env_ptrs.get(k) {
        return Ok(ptr);
    }
    let mut bytes = val.as_bytes().to_vec();
    bytes.truncate(4_095);
    bytes.push(0);
    let ptr = *env_cursor;
    *env_cursor = env_cursor.saturating_add((bytes.len() as u64).next_multiple_of(16));
    let addr = Address::new(space, ptr);
    ensure_page_mapped(emu, addr, bytes.len() as u64, PagePerm::R | PagePerm::INIT)?;
    emu.mmu_mut()
        .write_bytes_raw(addr, &bytes, true)
        .map_err(MemAccessFault::into_emu_exit)?;
    env_ptrs.insert(k.to_string(), ptr);
    Ok(ptr)
}
