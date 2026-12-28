//! Pure-Rust, zero-host-OS, `wasm32`-clean virtual PLT/GOT stub handler ([`PltStubHandler`]).
//!
//! Intercepts unresolved PLT/GOT calls via synthetic trampoline breakpoints and GOT slot
//! patching, wires `malloc`/`calloc`/`realloc`/`free` directly to `gndli_emu::AsanLite`,
//! reads `getenv` strictly from a caller-provided deterministic `BTreeMap`, and treats
//! `system`/`popen`/`exec*` as **100% virtual no-op oracles** — never invoking a host process.

use std::collections::BTreeMap;

use gndli_core::{Address, Perms, ProgramView, SymbolKind};
use gndli_emu::{EmuExit, Emulator, PagePerm};
use gndli_sleigh::CompiledIsa;

use crate::error::QueryError;
use crate::facts::normalize_callee_name;
pub(crate) use crate::plt_fmt::{ASAN_HEAP_BASE, ASAN_HEAP_SIZE};
pub use crate::plt_fmt::{
    CmpEvent, OverflowEvent, PltCallEvent, PltTrace, StubAbi, format_arg_index,
};
use crate::plt_fmt::{
    MAX_COPY_BYTES, ensure_page_mapped, exec_getenv, exec_memcpy, exec_memset, exec_printf_family,
    exec_strchr, exec_strcmp, exec_strcpy, exec_strtoint, read_c_string, with_asan,
};

/// Base address for synthetic PLT stub trampolines (fits in 32-bit and 64-bit guest spaces).
const STUB_TRAMP_BASE: u64 = 0x7000_0000;
/// Base address for deterministic virtual `getenv` backing strings.
const ENV_STR_BASE: u64 = 0x5800_0000;
/// Maximum single virtual allocation serviced by `malloc`/`calloc`/`realloc` (16 MiB).
const MAX_ALLOC_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum PLT call events recorded in a single trace.
const MAX_TRACE_EVENTS: usize = 4_096;

#[derive(Clone, Debug)]
struct StubEntry {
    callee: String,
    raw_callee: String,
    is_fortified: bool,
}

/// Deterministic virtual PLT/GOT stub dispatcher backed by emulator breakpoints.
#[derive(Clone, Debug)]
pub struct PltStubHandler {
    abi: StubAbi,
    stubs: BTreeMap<Address, StubEntry>,
    env: BTreeMap<String, String>,
    env_ptrs: BTreeMap<String, u64>,
    env_cursor: u64,
    stub_cursor: u64,
    heap_sizes: BTreeMap<u64, u64>,
    entry_sp: u64,
    slot_spans: BTreeMap<i64, u64>,
    readonly_ranges: Vec<(u64, u64)>,
    trace: PltTrace,
}

impl PltStubHandler {
    /// Construct a new handler configured for `isa`'s `.cspec` calling convention.
    #[must_use]
    pub fn new(isa: &CompiledIsa) -> Self {
        Self {
            abi: StubAbi::from_isa(isa),
            stubs: BTreeMap::new(),
            env: BTreeMap::new(),
            env_ptrs: BTreeMap::new(),
            env_cursor: ENV_STR_BASE,
            stub_cursor: STUB_TRAMP_BASE,
            heap_sizes: BTreeMap::new(),
            entry_sp: 0,
            slot_spans: BTreeMap::new(),
            readonly_ranges: Vec::new(),
            trace: PltTrace::default(),
        }
    }

    /// Borrow the resolved target [`StubAbi`].
    #[must_use]
    pub const fn abi(&self) -> &StubAbi {
        &self.abi
    }

    /// Replace the deterministic virtual environment consulted by `getenv` (never `std::env`).
    pub fn set_env(&mut self, env: BTreeMap<String, String>) {
        self.env = env;
        self.env_ptrs.clear();
        self.env_cursor = ENV_STR_BASE;
    }

    /// Configure active frame `entry_sp` and known `(stack_offset -> span_bytes)` hints.
    pub fn set_frame_bounds(&mut self, entry_sp: u64, slot_spans: BTreeMap<i64, u64>) {
        self.entry_sp = entry_sp;
        self.slot_spans = slot_spans;
    }

    /// Reset per-run trace, virtual `getenv` allocations, and live heap-size tracking.
    pub fn reset_run(&mut self) {
        self.trace = PltTrace {
            readonly_ranges: self.readonly_ranges.clone(),
            ..PltTrace::default()
        };
        self.env_ptrs.clear();
        self.env_cursor = ENV_STR_BASE;
        self.heap_sizes.clear();
    }

    /// Borrow the collected [`PltTrace`].
    #[must_use]
    pub const fn trace(&self) -> &PltTrace {
        &self.trace
    }

    /// Mutably borrow the collected [`PltTrace`].
    pub fn trace_mut(&mut self) -> &mut PltTrace {
        &mut self.trace
    }

    /// Return `true` if `addr` is registered as a virtual PLT stub breakpoint.
    #[must_use]
    pub fn has_stub(&self, addr: Address) -> bool {
        self.stubs.contains_key(&addr)
    }

    /// Register a single stub at `addr` and attach an emulator breakpoint.
    pub fn register_stub(&mut self, emu: &mut Emulator, addr: Address, raw_name: &str) {
        let callee = normalize_callee_name(raw_name);
        let base = raw_name.split('@').next().unwrap_or(raw_name);
        let is_fortified = base.starts_with("__") && base.ends_with("_chk");
        self.stubs.insert(
            addr,
            StubEntry {
                callee,
                raw_callee: raw_name.to_string(),
                is_fortified,
            },
        );
        emu.add_breakpoint(addr);
    }

    /// Install synthetic trampoline stubs for all symbolic relocations (GOT `GLOB_DAT` /
    /// `JUMP_SLOT`) and executable imported symbols in `view`, recording `READ && !WRITE` ranges.
    pub fn install(&mut self, emu: &mut Emulator, view: &ProgramView) -> Result<(), QueryError> {
        self.readonly_ranges.clear();
        for seg in view.segments() {
            if seg.perms.contains(Perms::READ) && !seg.perms.contains(Perms::WRITE) {
                self.readonly_ranges.push((seg.range.start, seg.range.end));
            }
        }
        self.trace.readonly_ranges = self.readonly_ranges.clone();

        let space = self.abi.default_space;
        let mut by_raw: BTreeMap<String, Address> = BTreeMap::new();
        let nop = self.abi.nop_bytes();
        for reloc in view.relocations() {
            let Some(sid) = reloc.target_symbol else {
                continue;
            };
            let Some(sym) = view.symbol(sid) else {
                continue;
            };
            if sym.name.is_empty() {
                continue;
            }
            let tramp = if let Some(&existing) = by_raw.get(&sym.name) {
                existing
            } else {
                let t = Address::new(space, self.stub_cursor);
                self.stub_cursor = self.stub_cursor.saturating_add(16);
                ensure_page_mapped(emu, t, 16, PagePerm::RX | PagePerm::INIT)
                    .map_err(|e| QueryError::VerifyError(format!("map PLT stub: {e}")))?;
                let _wr = emu.mmu_mut().write_bytes_raw(t, nop, true);
                self.register_stub(emu, t, &sym.name);
                by_raw.insert(sym.name.clone(), t);
                t
            };
            let ptr_bytes = self.abi.encode_ptr(tramp.offset);
            let _patch = emu.mmu_mut().write_bytes_raw(reloc.addr, &ptr_bytes, true);
        }

        for sym in view.symbols() {
            if matches!(sym.kind, SymbolKind::Import)
                && sym.addr.offset != 0
                && !self.stubs.contains_key(&sym.addr)
                && view
                    .segment_at(sym.addr)
                    .is_some_and(|s| s.perms.contains(Perms::EXECUTE))
            {
                self.register_stub(emu, sym.addr, &sym.name);
            }
        }
        Ok(())
    }

    /// Dispatch a breakpoint hit at `addr`. Returns `Ok(true)` if handled as a PLT stub,
    /// `Ok(false)` if not owned by this handler, or `Err(EmuExit)` on sanitizer trap or halt.
    pub fn handle_breakpoint(
        &mut self,
        emu: &mut Emulator,
        addr: Address,
    ) -> Result<bool, EmuExit> {
        let Some(entry) = self.stubs.get(&addr).cloned() else {
            return Ok(false);
        };
        let args: Vec<u64> = (0..6).map(|i| self.abi.read_arg(emu, i)).collect();
        let ret_addr = self.abi.peek_ret_addr(emu);
        let space = self.abi.default_space;
        let mut str_args = BTreeMap::new();
        let read_s = |idx: usize, map: &mut BTreeMap<usize, String>| {
            if let Some(b) = read_c_string(emu, space, args[idx], MAX_COPY_BYTES) {
                map.insert(idx, String::from_utf8_lossy(&b).into_owned());
            }
        };
        let slot_hint = match entry.callee.as_str() {
            "memcpy" | "memmove" | "strcpy" | "strncpy" | "strcat" | "strncat" | "sprintf"
            | "vsprintf" | "gets" => self.compute_stack_slot_hint(emu, args[0]),
            _ => None,
        };

        let ret_val = match entry.callee.as_str() {
            "malloc" => self.stub_malloc(emu, args[0], false)?,
            "calloc" => self.stub_malloc(emu, args[0].saturating_mul(args[1]), true)?,
            "realloc" => self.stub_realloc(emu, args[0], args[1], ret_addr)?,
            "free" => {
                self.stub_free(emu, args[0], ret_addr)?;
                0
            }
            "memcpy" | "memmove" => {
                exec_memcpy(&self.abi, emu, &mut self.trace, args[0], args[1], args[2])?
            }
            "memset" => exec_memset(&self.abi, emu, args[0], args[1] as u8, args[2]),
            "strcpy" => {
                read_s(1, &mut str_args);
                exec_strcpy(&self.abi, emu, &mut self.trace, args[0], args[1], None)
            }
            "strncpy" => {
                read_s(1, &mut str_args);
                exec_strcpy(
                    &self.abi,
                    emu,
                    &mut self.trace,
                    args[0],
                    args[1],
                    Some(args[2]),
                )
            }
            "strcat" => {
                read_s(1, &mut str_args);
                let dlen =
                    read_c_string(emu, space, args[0], MAX_COPY_BYTES).map_or(0, |b| b.len());
                let dst = args[0].wrapping_add(dlen as u64);
                let _r = exec_strcpy(&self.abi, emu, &mut self.trace, dst, args[1], None);
                args[0]
            }
            "strlen" => {
                read_s(0, &mut str_args);
                str_args.get(&0).map_or(0, |s| s.len() as u64)
            }
            "strcmp" => exec_strcmp(
                &self.abi,
                emu,
                &mut self.trace,
                args[0],
                args[1],
                None,
                &mut str_args,
            ),
            "strncmp" => exec_strcmp(
                &self.abi,
                emu,
                &mut self.trace,
                args[0],
                args[1],
                Some(args[2]),
                &mut str_args,
            ),
            "strchr" => exec_strchr(&self.abi, emu, args[0], args[1] as u8),
            "strtoul" | "strtoull" => exec_strtoint(
                &self.abi,
                emu,
                &mut self.trace,
                args[0],
                args[1],
                args[2] as u32,
                false,
                &mut str_args,
            ),
            "strtol" | "strtoll" => exec_strtoint(
                &self.abi,
                emu,
                &mut self.trace,
                args[0],
                args[1],
                args[2] as u32,
                true,
                &mut str_args,
            ),
            "atoi" | "atol" => exec_strtoint(
                &self.abi,
                emu,
                &mut self.trace,
                args[0],
                0,
                10,
                true,
                &mut str_args,
            ),
            "snprintf" | "sprintf" | "printf" | "fprintf" | "vprintf" | "vfprintf" | "vsprintf"
            | "vsnprintf" => exec_printf_family(
                &self.abi,
                emu,
                &mut self.trace,
                &entry.callee,
                entry.is_fortified,
                &args,
                &mut str_args,
            ),
            "puts" => {
                read_s(0, &mut str_args);
                if let Some(s) = str_args.get(&0) {
                    self.trace.push_stdout(s.as_bytes());
                    self.trace.push_stdout(b"\n");
                    (s.len() + 1) as u64
                } else {
                    0
                }
            }
            "getenv" => {
                read_s(0, &mut str_args);
                exec_getenv(
                    space,
                    emu,
                    &self.env,
                    &mut self.env_ptrs,
                    &mut self.env_cursor,
                    &mut self.trace,
                    str_args.get(&0).map(String::as_str),
                )?
            }
            // Virtual no-op oracle: record command string, NEVER invoke a host OS process!
            "system" | "popen" | "execve" | "execl" | "execlp" | "execvp" => {
                read_s(0, &mut str_args);
                0
            }
            "exit" | "_exit" | "abort" | "__stack_chk_fail" => return Err(EmuExit::Halted),
            _ => 0,
        };

        if self.trace.events.len() < MAX_TRACE_EVENTS {
            self.trace.events.push(PltCallEvent {
                callee: entry.callee,
                raw_callee: entry.raw_callee,
                is_fortified: entry.is_fortified,
                addr,
                ret_addr,
                args,
                str_args,
                stack_slot_hint: slot_hint,
            });
        }
        self.abi.write_ret(emu, ret_val);
        let _next = self.abi.return_to_caller(emu)?;
        Ok(true)
    }

    fn compute_stack_slot_hint(&self, emu: &Emulator, dst: u64) -> Option<u64> {
        if self.entry_sp == 0 || dst >= self.entry_sp {
            return None;
        }
        let dist = self.entry_sp - dst;
        if dist > 0x2_0000 {
            return None;
        }
        let mut bound = dist;
        if self.abi.lr_vn.is_none() {
            let saved_fp = self.entry_sp.saturating_sub(u64::from(self.abi.ptr_bytes));
            if self.abi.read_fp(emu) == Some(saved_fp) && dst < saved_fp {
                bound = bound.min(saved_fp - dst);
            }
        }
        if let Some(&span) = self.slot_spans.get(&-(dist as i64))
            && span > 0
        {
            bound = bound.min(span);
        }
        Some(bound)
    }

    fn stub_malloc(&mut self, emu: &mut Emulator, size: u64, zero: bool) -> Result<u64, EmuExit> {
        if size > MAX_ALLOC_BYTES {
            return Ok(0);
        }
        let ptr = match with_asan(self.abi.default_space, emu, |a, m| a.alloc(m, size, 16)) {
            Ok(p) => p,
            Err(EmuExit::HostTrap(_)) => return Ok(0),
            Err(err) => return Err(err),
        };
        if zero && size > 0 {
            static ZERO_CHUNK: [u8; 4_096] = [0u8; 4_096];
            let mut off = 0u64;
            while off < size {
                let n = (size - off).min(ZERO_CHUNK.len() as u64) as usize;
                emu.mmu_mut()
                    .write_bytes_raw(
                        Address::new(self.abi.default_space, ptr.saturating_add(off)),
                        &ZERO_CHUNK[..n],
                        true,
                    )
                    .map_err(|fault| {
                        EmuExit::HostTrap(format!("calloc zero-fill failed at +0x{off:x}: {fault}"))
                    })?;
                off += n as u64;
            }
        }
        self.heap_sizes.insert(ptr, size);
        Ok(ptr)
    }

    fn stub_free(&mut self, emu: &mut Emulator, ptr: u64, pc: Address) -> Result<(), EmuExit> {
        self.heap_sizes.remove(&ptr);
        let res = with_asan(self.abi.default_space, emu, |a, m| a.free(m, ptr, pc));
        if let Err(EmuExit::SanitizerTrap {
            kind,
            addr,
            ref detail,
        }) = res
        {
            self.trace.sanitizer_trap = Some((kind, addr.offset, detail.clone()));
        }
        res
    }

    fn stub_realloc(
        &mut self,
        emu: &mut Emulator,
        ptr: u64,
        size: u64,
        pc: Address,
    ) -> Result<u64, EmuExit> {
        if ptr == 0 {
            return self.stub_malloc(emu, size, false);
        }
        if size == 0 {
            self.stub_free(emu, ptr, pc)?;
            return Ok(0);
        }
        let old = self.heap_sizes.get(&ptr).copied().unwrap_or(0);
        let new_ptr = self.stub_malloc(emu, size, false)?;
        if new_ptr != 0 {
            let _cp = exec_memcpy(&self.abi, emu, &mut self.trace, new_ptr, ptr, old.min(size))?;
            self.stub_free(emu, ptr, pc)?;
        }
        Ok(new_ptr)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use gndli_sleigh::CompileConfig;

    use super::*;

    #[test]
    fn calloc_zero_fills_beyond_max_copy_bytes() {
        let slaspec = "define endian=little;\ndefine alignment=1;\ndefine space ram type=ram_space size=4 default;\ndefine space register type=register_space size=4;\ndefine register offset=0 size=4 [ pc r0 ];\ndefine token op(8) opc=(0,7);\n:nop is opc=0x00 { }\n";
        let isa = Arc::new(
            CompiledIsa::from_slaspec_str("tiny.slaspec", slaspec, CompileConfig::default())
                .expect("compile tiny isa"),
        );
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        let mut stubs = PltStubHandler::new(&isa);
        let big = (MAX_COPY_BYTES as u64) + 5_000;
        let ptr = stubs
            .stub_malloc(&mut emu, big, true)
            .expect("calloc succeeded");
        assert_ne!(ptr, 0);
        // Check a byte well past `MAX_COPY_BYTES` is both initialized and zero.
        let probe_addr = Address::new(
            stubs.abi.default_space,
            ptr + (MAX_COPY_BYTES as u64) + 2_500,
        );
        let mut byte = [0xffu8; 1];
        emu.mmu_mut()
            .read_bytes(probe_addr, &mut byte)
            .expect("tail byte initialized");
        assert_eq!(byte[0], 0);
    }
}
