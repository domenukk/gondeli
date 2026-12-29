// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dynamic observability helpers for `emu_run`: `BitExact` taint source/sink tracking,
//! `TSan4B`/`UBSan`/`LSan` wiring, `ViolationRing` draining, and allocator hook installation.

#![forbid(unsafe_code)]

mod deep;

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, Perms, ProgramView};
use gndli_emu::{
    AT_BASE, AT_ENTRY, AT_PHDR, AT_PHENT, AT_PHNUM, AllocHookRouter, AllocWireConfig, CodeInjector,
    CpuState, DEFAULT_STACK_TOP, EmuExit, Emulator, LinuxUserEnv, LsanScanner, PAGE_SIZE,
    SanitizerConfig, Tsan4B, UbsanChecker, UserSanitizerSuite, ViolationCode, ViolationRing,
};
use gndli_lift::LiftCache;
use gndli_loader::LoadReport;
use gndli_sleigh::{CompiledIsa, DecodedInst, IsaInfo, PcodeInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::error::AgentError;
use crate::session_emu::{EmuFidelityDto, EmuFidelityHitDto};
use deep::collect_stripped_alloc_hints;

/// Maximum number of entries in `taint_regs`, `taint_mem`, `taint_sink_regs`, or `taint_sink_mem`.
const MAX_TAINT_SPECS: usize = 256;

/// Maximum length of a single user-specified taint memory range (`16 MiB`).
const MAX_TAINT_RANGE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of formatted sanitizer reports returned in a single [`crate::EmuRunSummary`].
const MAX_SANITIZER_REPORTS: usize = 256;

/// Maximum number of register values collected as roots for a conservative `LSan` scan.
const MAX_LSAN_REG_ROOTS: usize = 256;

/// Maximum combined byte size of guest `argv` and `envp` strings (including NUL terminators)
/// placed on the initial 64 KiB Linux user-mode stack.
const MAX_GUEST_ARG_ENV_BYTES: usize = 32 * 1024;

/// Maximum number of guest `argv` or `envp` entries accepted by `emu_run`.
pub(crate) const MAX_GUEST_ARG_ENV_COUNT: usize = 1_024;

/// Default stack-pointer alignment headroom below `DEFAULT_STACK_TOP` when no `argv`/`envp` frame
/// is requested.
const DEFAULT_SP_HEADROOM: u64 = 16;

/// Validate guest `argv` and `envp` (`KEY=VAL`) lists before constructing a Linux user stack.
pub(crate) fn validate_guest_argv_envp(argv: &[String], envp: &[String]) -> Result<(), AgentError> {
    if argv.len() > MAX_GUEST_ARG_ENV_COUNT {
        return Err(AgentError::InvalidArgument(format!(
            "guest argv count {} exceeds maximum {MAX_GUEST_ARG_ENV_COUNT}",
            argv.len()
        )));
    }
    if envp.len() > MAX_GUEST_ARG_ENV_COUNT {
        return Err(AgentError::InvalidArgument(format!(
            "guest envp count {} exceeds maximum {MAX_GUEST_ARG_ENV_COUNT}",
            envp.len()
        )));
    }
    let mut total = 0usize;
    for (idx, arg) in argv.iter().enumerate() {
        if arg.contains('\0') {
            return Err(AgentError::InvalidArgument(format!(
                "guest argv[{idx}] must not contain NUL bytes"
            )));
        }
        total = total.saturating_add(arg.len()).saturating_add(1);
    }
    for (idx, entry) in envp.iter().enumerate() {
        if entry.contains('\0') {
            return Err(AgentError::InvalidArgument(format!(
                "guest envp[{idx}] must not contain NUL bytes"
            )));
        }
        let Some((key, _val)) = entry.split_once('=') else {
            return Err(AgentError::InvalidArgument(format!(
                "invalid guest env entry `{entry}` (expected KEY=VAL)"
            )));
        };
        if key.is_empty() {
            return Err(AgentError::InvalidArgument(format!(
                "invalid guest env entry `{entry}` (key must not be empty)"
            )));
        }
        total = total.saturating_add(entry.len()).saturating_add(1);
    }
    if total > MAX_GUEST_ARG_ENV_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "combined guest argv/envp size {total} exceeds maximum {MAX_GUEST_ARG_ENV_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Initialize the Linux user-mode stack pointer and, when `argv` or `envp` is non-empty, write a
/// full SysV/Linux initial stack frame (`argc`, `argv`, `envp`, `auxv`) via
/// [`LinuxUserEnv::setup_initial_stack`].
pub(crate) fn init_linux_user_stack(
    env: &mut LinuxUserEnv,
    emu: &mut Emulator,
    load_report: Option<&LoadReport>,
    argv: &[String],
    envp: &[String],
) -> Result<(), AgentError> {
    if argv.is_empty() && envp.is_empty() {
        if let Some(sp_name) = emu.isa_info().stack_pointer.clone() {
            let _set = emu.set_reg(
                &sp_name,
                u128::from(DEFAULT_STACK_TOP - DEFAULT_SP_HEADROOM),
            );
        }
        return Ok(());
    }
    let argv_refs: Vec<&str> = argv.iter().map(String::as_str).collect();
    let envp_refs: Vec<&str> = envp.iter().map(String::as_str).collect();
    let extra_auxv: Vec<(u64, u64)> = match load_report.and_then(|r| r.auxv) {
        Some(aux) => vec![
            (AT_PHDR, aux.phdr_vaddr),
            (AT_PHENT, aux.phent),
            (AT_PHNUM, aux.phnum),
            (AT_ENTRY, aux.entry),
            (AT_BASE, aux.base),
        ],
        None => Vec::new(),
    };
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let _sp = env
        .setup_initial_stack(
            &mut cpu,
            emu.mmu_mut(),
            &info,
            DEFAULT_STACK_TOP,
            &argv_refs,
            &envp_refs,
            &extra_auxv,
        )
        .map_err(|exit| {
            AgentError::InvalidArgument(format!("failed to build initial Linux user stack: {exit}"))
        })?;
    *emu.cpu_mut() = cpu;
    Ok(())
}

/// Maximum cumulative guest memory bytes scanned as roots for a conservative `LSan` scan (`64 MiB`).
const MAX_LSAN_TOTAL_SCAN_BYTES: u64 = 64 * 1024 * 1024;

/// Default single-threaded guest TID assigned to [`UserSanitizerSuite`] during `emu_run`.
const DEFAULT_EMU_TID: u32 = 1;

/// Non-zero `BitExact` taint tag applied to explicit taint source bytes.
const TAINT_SOURCE_TAG: u32 = 1;

/// Contiguous guest memory byte range `[addr, addr + len)` used for taint sources and sinks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaintMemRange {
    /// Start guest virtual address.
    pub addr: u64,
    /// Byte length (must be in `1..=16_777_216`).
    pub len: usize,
}

/// Decoded `--sanitize` / MCP `emu.sanitize` configuration spanning inline and user sanitizers.
#[derive(Clone, Debug, Default)]
pub(crate) struct ParsedSanitizer {
    pub(crate) config: SanitizerConfig,
    pub(crate) enable_mte: bool,
    pub(crate) enable_tsan: bool,
    pub(crate) enable_ubsan: bool,
    pub(crate) enable_lsan: bool,
}

impl ParsedSanitizer {
    pub(crate) const fn needs_user_suite(&self) -> bool {
        self.enable_tsan || self.enable_ubsan
    }
}

/// Parse a `sanitize` selector supporting single or comma-separated modes
/// (`asan|msan|mte|scs|tsan|ubsan|lsan`, e.g. `"asan,lsan"`, `"asan,ubsan"`).
pub(crate) fn parse_sanitize_mode(raw: &str) -> Result<ParsedSanitizer, AgentError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidArgument(
            "invalid sanitize mode `` (expected comma-separated asan|msan|mte|scs|tsan|ubsan|lsan)"
                .to_string(),
        ));
    }
    let mut out = ParsedSanitizer::default();
    for part in trimmed.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "asan" => out.config.asan_heap = true,
            "msan" => out.config.msan_uninit = true,
            "scs" => out.config.shadow_call_stack = true,
            "mte" => out.enable_mte = true,
            "tsan" => out.enable_tsan = true,
            "ubsan" => out.enable_ubsan = true,
            "lsan" => out.enable_lsan = true,
            other => {
                return Err(AgentError::InvalidArgument(format!(
                    "invalid sanitize mode `{other}` (expected asan|msan|mte|scs|tsan|ubsan|lsan)"
                )));
            }
        }
    }
    Ok(out)
}

/// Thread-safe [`CodeInjector`] adapter sharing a [`UserSanitizerSuite`] with `finalize_emu_run`.
pub(crate) struct SharedUserSanitizer(pub(crate) Arc<Mutex<UserSanitizerSuite>>);

impl CodeInjector for SharedUserSanitizer {
    fn is_active(&self) -> bool {
        self.0.lock().is_ok_and(|guard| guard.is_active())
    }

    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_insn_start(addr, decoded, cpu);
        }
    }

    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_arith(addr, op, lhs, rhs, width);
        }
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_mem_read(addr, size);
        }
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_mem_read_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_mem_write(addr, size);
        }
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_mem_write_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_mem_fault(pc, addr, size, is_write);
        }
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        match self.0.lock() {
            Ok(mut g) => g.take_pending_trap(),
            Err(_poisoned) => None,
        }
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if let Ok(mut guard) = self.0.lock() {
            guard.on_pcode_op(addr, inst, effective_addr);
        }
    }
}

/// Chains two [`CodeInjector`] instances when multiple observability probes are attached.
pub(crate) struct CompositeCodeInjector {
    first: Box<dyn CodeInjector>,
    second: Box<dyn CodeInjector>,
}

impl CompositeCodeInjector {
    pub(crate) fn new(first: Box<dyn CodeInjector>, second: Box<dyn CodeInjector>) -> Self {
        Self { first, second }
    }
}

impl CodeInjector for CompositeCodeInjector {
    fn is_active(&self) -> bool {
        self.first.is_active() || self.second.is_active()
    }

    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        self.first.on_insn_start(addr, decoded, cpu);
        self.second.on_insn_start(addr, decoded, cpu);
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        self.first.on_edge(from, to, is_indirect);
        self.second.on_edge(from, to, is_indirect);
    }

    fn on_cmp(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        self.first.on_cmp(addr, op, lhs, rhs, width);
        self.second.on_cmp(addr, op, lhs, rhs, width);
    }

    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        self.first.on_arith(addr, op, lhs, rhs, width);
        self.second.on_arith(addr, op, lhs, rhs, width);
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        self.first.on_mem_read(addr, size);
        self.second.on_mem_read(addr, size);
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        self.first.on_mem_read_atomic(addr, size, is_atomic);
        self.second.on_mem_read_atomic(addr, size, is_atomic);
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        self.first.on_mem_write(addr, size);
        self.second.on_mem_write(addr, size);
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        self.first.on_mem_write_atomic(addr, size, is_atomic);
        self.second.on_mem_write_atomic(addr, size, is_atomic);
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        self.first.on_mem_fault(pc, addr, size, is_write);
        self.second.on_mem_fault(pc, addr, size, is_write);
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        self.first
            .take_pending_trap()
            .or_else(|| self.second.take_pending_trap())
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        self.first.on_pcode_op(addr, inst, effective_addr);
        self.second.on_pcode_op(addr, inst, effective_addr);
    }
}

/// Install optional combined user-sanitizer and hardware fault/timing probe [`CodeInjector`] on `emu`.
pub(crate) fn install_emu_injectors(
    emu: &mut Emulator,
    user_sanitizer: Option<&Arc<Mutex<UserSanitizerSuite>>>,
    attack_probe: Option<&crate::session_emu_attack::EmuAttackProbe>,
) {
    let combined: Option<Box<dyn CodeInjector>> = match (user_sanitizer, attack_probe) {
        (Some(suite), Some(probe)) => Some(Box::new(CompositeCodeInjector::new(
            Box::new(SharedUserSanitizer(Arc::clone(suite))),
            probe.to_injector(),
        ))),
        (Some(suite), None) => Some(Box::new(SharedUserSanitizer(Arc::clone(suite)))),
        (None, Some(probe)) => Some(probe.to_injector()),
        (None, None) => None,
    };
    if let Some(inj) = combined {
        emu.set_code_injector(Some(inj));
    }
}

/// Construct a shared [`UserSanitizerSuite`] for `parsed` (`None` when neither `tsan` nor `ubsan`).
pub(crate) fn build_user_sanitizer_suite(
    parsed: &ParsedSanitizer,
    ubsan_align: bool,
    ubsan_trap: bool,
) -> Option<Arc<Mutex<UserSanitizerSuite>>> {
    if !parsed.needs_user_suite() {
        return None;
    }
    let ubsan = parsed.enable_ubsan.then(|| {
        let mut checker = UbsanChecker::new();
        checker.set_check_alignment(ubsan_align);
        checker.set_trap_on_error(ubsan_trap);
        checker
    });
    Some(Arc::new(Mutex::new(UserSanitizerSuite {
        tsan: parsed.enable_tsan.then(Tsan4B::new),
        ubsan,
        cxx_eh: None,
        active_tid: DEFAULT_EMU_TID,
    })))
}

/// Ensure a bounded [`ViolationRing`] is installed on `emu.extras_mut()` when observability is on.
pub(crate) fn ensure_violation_ring(emu: &mut Emulator) {
    let extras = emu.extras_mut();
    if extras.violation_ring.is_none() {
        extras.violation_ring = Some(Arc::new(ViolationRing::default()));
    }
}

/// Validate register names and memory ranges for taint sources/sinks before executing guest code.
pub(crate) fn validate_taint_spec(
    isa: &IsaInfo,
    regs: &[String],
    mem: &[TaintMemRange],
    label: &str,
) -> Result<(), AgentError> {
    if regs.len() > MAX_TAINT_SPECS {
        return Err(AgentError::InvalidArgument(format!(
            "`{label}` register count {} exceeds maximum {MAX_TAINT_SPECS}",
            regs.len()
        )));
    }
    if mem.len() > MAX_TAINT_SPECS {
        return Err(AgentError::InvalidArgument(format!(
            "`{label}` memory range count {} exceeds maximum {MAX_TAINT_SPECS}",
            mem.len()
        )));
    }
    for name in regs {
        if isa.registers.varnode_by_name(name).is_none() {
            return Err(AgentError::InvalidArgument(format!(
                "unknown register `{name}` in `{label}`"
            )));
        }
    }
    for range in mem {
        if range.len == 0 || range.len > MAX_TAINT_RANGE_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "`{label}` range length {} out of bounds 1..={MAX_TAINT_RANGE_BYTES}",
                range.len
            )));
        }
        if range.addr.checked_add(range.len as u64).is_none() {
            return Err(AgentError::InvalidArgument(format!(
                "`{label}` range {:#x} + {} overflows u64",
                range.addr, range.len
            )));
        }
    }
    Ok(())
}

/// Seed explicit taint sources into `emu`'s unified `BitExact` shadow state.
pub(crate) fn seed_taint_sources(
    emu: &mut Emulator,
    isa: &IsaInfo,
    taint_regs: &[String],
    taint_mem: &[TaintMemRange],
) {
    let shadow = emu.shadow_mut();
    for name in taint_regs {
        if let Some(vn) = isa.registers.varnode_by_name(name)
            && let (Ok(off), Ok(sz)) = (usize::try_from(vn.offset), usize::try_from(vn.size))
        {
            shadow.set_reg_range(off, sz, TAINT_SOURCE_TAG);
        }
    }
    for range in taint_mem {
        shadow.set_mem_range(range.addr, range.len, TAINT_SOURCE_TAG);
    }
}

/// Convert [`gndli_core::Perms`] flags into [`gndli_emu::PagePerm`].
pub(crate) fn perms_to_page_perm(p: Perms) -> gndli_emu::PagePerm {
    let mut out = gndli_emu::PagePerm::MAP;
    if p.contains(Perms::READ) {
        out |= gndli_emu::PagePerm::READ;
    }
    if p.contains(Perms::WRITE) {
        out |= gndli_emu::PagePerm::WRITE;
    }
    if p.contains(Perms::EXECUTE) {
        out |= gndli_emu::PagePerm::EXEC;
    }
    out
}

/// Serialize a [`gndli_emu::FidelityTracker`] into a strongly-typed [`EmuFidelityDto`].
pub(crate) fn serialize_emu_fidelity_dto(tracker: &gndli_emu::FidelityTracker) -> EmuFidelityDto {
    let hits: Vec<EmuFidelityHitDto> = tracker
        .counts()
        .iter()
        .map(|((comp, fid), &count)| EmuFidelityHitDto {
            component: comp.clone(),
            fidelity: fid.to_string(),
            count,
        })
        .collect();
    EmuFidelityDto {
        hits,
        total_hits: tracker.counts().values().copied().sum::<u64>(),
    }
}

/// Aggregated post-run taint and sanitizer findings attached to [`crate::EmuRunSummary`].
#[derive(Clone, Debug, Default)]
pub(crate) struct EmuObsFinalize {
    pub(crate) taint_sinks: usize,
    pub(crate) sanitizer_findings: usize,
    pub(crate) sanitizer_reports: Vec<String>,
    pub(crate) violation_ring_dropped: u64,
}

/// Inputs required by [`collect_emu_obs`] after an `emu_run` finishes.
pub(crate) struct EmuObsCollectInput<'a> {
    pub(crate) isa: &'a IsaInfo,
    pub(crate) space: AddressSpaceId,
    pub(crate) taint_enabled: bool,
    pub(crate) sink_regs: &'a [String],
    pub(crate) sink_mem: &'a [TaintMemRange],
    pub(crate) user_sanitizer: Option<&'a Arc<Mutex<UserSanitizerSuite>>>,
    pub(crate) enable_lsan: bool,
    pub(crate) sanitizer_trap: Option<&'a str>,
}

fn push_report(out: &mut EmuObsFinalize, msg: String) {
    out.sanitizer_findings = out.sanitizer_findings.saturating_add(1);
    if out.sanitizer_reports.len() < MAX_SANITIZER_REPORTS {
        out.sanitizer_reports.push(msg);
    }
}

/// Collect `BitExact` taint sink hits, `ViolationRing` records, `TSan4B`/`UBSan`, and `LSan` leaks.
pub(crate) fn collect_emu_obs(
    emu: &mut Emulator,
    input: &EmuObsCollectInput<'_>,
) -> EmuObsFinalize {
    let mut out = EmuObsFinalize::default();

    if input.taint_enabled {
        let shadow = emu.shadow_mut();
        for name in input.sink_regs {
            if let Some(vn) = input.isa.registers.varnode_by_name(name)
                && let (Ok(off), Ok(sz)) = (usize::try_from(vn.offset), usize::try_from(vn.size))
                && shadow.get_reg_range(off, sz) != 0
            {
                out.taint_sinks = out.taint_sinks.saturating_add(1);
            }
        }
        for range in input.sink_mem {
            if shadow.get_mem_range(range.addr, range.len) != 0 {
                out.taint_sinks = out.taint_sinks.saturating_add(1);
            }
        }
    }

    if let Some(ring) = emu.extras().and_then(|e| e.violation_ring.clone()) {
        while let Some(rec) = ring.try_pop() {
            if rec.code == ViolationCode::TaintSink {
                out.taint_sinks = out.taint_sinks.saturating_add(1);
            } else {
                push_report(
                    &mut out,
                    format!("{:?} at pc={:#x} addr={:#x}", rec.code, rec.pc, rec.addr),
                );
            }
        }
        let dropped = ring.dropped();
        if dropped > 0 {
            out.violation_ring_dropped = dropped;
            tracing::warn!(dropped, "ViolationRing overflowed during emu_run");
            let msg = format!("ViolationRing overflow: {dropped} record(s) dropped");
            if out.sanitizer_reports.len() < MAX_SANITIZER_REPORTS {
                out.sanitizer_reports.push(msg);
            } else if let Some(last) = out.sanitizer_reports.last_mut() {
                *last = msg;
            }
        }
    }

    if let Some(suite_arc) = input.user_sanitizer
        && let Ok(suite) = suite_arc.lock()
    {
        for finding in suite.all_findings() {
            push_report(
                &mut out,
                format!(
                    "{:?} tid={} pc={:#x} addr={:#x}: {}",
                    finding.kind, finding.tid, finding.pc, finding.addr, finding.detail
                ),
            );
        }
    }

    if input.enable_lsan {
        collect_lsan_leaks(emu, input.isa, input.space, &mut out);
    }

    if let Some(trap_msg) = input.sanitizer_trap
        && !out.sanitizer_reports.iter().any(|r| r.contains(trap_msg))
    {
        push_report(&mut out, trap_msg.to_string());
    }

    out
}

#[derive(Clone, Copy)]
struct HeapArenaSpan {
    start: u64,
    end: u64,
}

fn collect_lsan_leaks(
    emu: &Emulator,
    isa: &IsaInfo,
    space: AddressSpaceId,
    out: &mut EmuObsFinalize,
) {
    let Some(router) = emu.extras().and_then(|e| e.alloc_router.as_ref()) else {
        return;
    };
    let allocator = router.allocator();
    let heap_span = (allocator.space() == space && allocator.limit() > allocator.base()).then_some(
        HeapArenaSpan {
            start: allocator.base(),
            end: allocator.limit(),
        },
    );
    let mut reg_roots = Vec::new();
    for rdef in isa.registers.all().iter().take(MAX_LSAN_REG_ROOTS) {
        if rdef.size <= 8
            && let Ok(val) = emu.get_reg(&rdef.name)
            && let Ok(narrow) = u64::try_from(val)
            && narrow != 0
        {
            reg_roots.push(narrow);
        }
    }
    let page_bytes = PAGE_SIZE as u64;
    let mut pfns = emu.mmu().mapped_pfns_in_space(space);
    pfns.sort_unstable();
    pfns.dedup();
    // Exclude the DropInAllocator heap arena itself so self-referential/cyclic leaked chunks
    // and stale pointers in freed/quarantined blocks are not treated as GC roots; LsanScanner's
    // worklist traces reachable live heap allocations transitively from non-heap roots.
    if let Some(heap) = heap_span {
        pfns.retain(|&pfn| {
            let page_start = pfn.saturating_mul(page_bytes);
            let page_last = page_start.saturating_add(page_bytes - 1);
            page_last < heap.start || page_start >= heap.end
        });
    }
    let mut mem_roots: Vec<(AddressSpaceId, u64, u64)> = Vec::new();
    let mut scanned = 0u64;
    let mut idx = 0usize;
    while idx < pfns.len() && scanned < MAX_LSAN_TOTAL_SCAN_BYTES {
        let start_pfn = pfns[idx];
        let mut run_pages = 1u64;
        while idx + (run_pages as usize) < pfns.len()
            && pfns[idx + (run_pages as usize)] == start_pfn.saturating_add(run_pages)
            && run_pages.saturating_mul(page_bytes) < LsanScanner::MAX_ROOT_SCAN_BYTES
        {
            run_pages += 1;
        }
        let len = run_pages
            .saturating_mul(page_bytes)
            .min(LsanScanner::MAX_ROOT_SCAN_BYTES)
            .min(MAX_LSAN_TOTAL_SCAN_BYTES.saturating_sub(scanned));
        if len > 0 {
            mem_roots.push((space, start_pfn.saturating_mul(page_bytes), len));
            scanned = scanned.saturating_add(len);
        }
        idx += run_pages as usize;
    }
    let ptr_bytes = usize::try_from(isa.addr_bits / 8).unwrap_or(8).clamp(4, 8);
    let report = LsanScanner::scan(
        router.allocator(),
        emu.mmu(),
        &reg_roots,
        &mem_roots,
        ptr_bytes,
        isa.endian,
    );
    for leak in report.leaks {
        push_report(
            out,
            format!("LSan leak at {:#x} ({} bytes)", leak.ptr, leak.size),
        );
    }
}

/// Build, populate (symbols + optional `--deep-alloc-detect`), and install an [`AllocHookRouter`].
///
/// Returns the total number of installed hook addresses.
pub(crate) fn install_alloc_router_for_run(
    emu: &mut Emulator,
    view: Option<&ProgramView>,
    isa: &Arc<CompiledIsa>,
    lift_cache: &Arc<dyn LiftCache>,
    cfg: AllocWireConfig,
) -> Result<usize, AgentError> {
    let deep = cfg.deep_alloc_detect;
    let is_dropin = cfg.policy.dropin_mode().is_some();
    let space = cfg.space;
    let mut router = AllocHookRouter::new(cfg).map_err(AgentError::InvalidArgument)?;
    if let Some(v) = view {
        let _sym_hooks = router.install_from_symbols(
            v.symbols()
                .map(|s| (s.name.as_str(), s.addr))
                .chain(v.functions().map(|f| (f.name.as_str(), f.entry))),
        );
        if deep && is_dropin {
            let existing: BTreeSet<u64> = router.hook_addresses().into_iter().collect();
            let hints = collect_stripped_alloc_hints(v, isa, lift_cache, space, &existing);
            let _deep_hits = router.install_deep_hints(&hints);
        }
    } else {
        let _override_hooks = router.install_from_symbols(std::iter::empty::<(&str, Address)>());
    }
    let installed = router.hook_addresses().len();
    if is_dropin && installed == 0 {
        tracing::warn!("alloc router installed 0 hooks (pass symbols or enable deep_alloc_detect)");
    }
    emu.install_alloc_router(router);
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gndli_emu::ViolationRecord;

    #[test]
    fn parse_taint_ranges_and_strings() {
        const ADDR_A: u64 = 0x1000;
        const ADDR_B: u64 = 0x2000;
        const LEN_A: usize = 8;
        const LEN_B: usize = 16;
        let inputs: Vec<crate::mcp_v2_args::TaintMemRangeInput> =
            serde_json::from_str(r#"["0x1000:8", {"addr": 8192, "len": 16}]"#)
                .expect("decode ranges");
        let parsed = crate::mcp_v2_args::TaintMemRangeInput::parse_list(&inputs, "taint_mem")
            .expect("parse ranges");
        assert_eq!(
            parsed,
            vec![
                TaintMemRange {
                    addr: ADDR_A,
                    len: LEN_A
                },
                TaintMemRange {
                    addr: ADDR_B,
                    len: LEN_B
                },
            ]
        );
        let bad = [crate::mcp_v2_args::TaintMemRangeInput::Spec(
            "bad".to_string(),
        )];
        assert!(crate::mcp_v2_args::TaintMemRangeInput::parse_list(&bad, "taint_mem").is_err());

        let ring = ViolationRing::default();
        assert!(ring.try_push(ViolationRecord {
            code: ViolationCode::TaintSink,
            pc: ADDR_A,
            addr: ADDR_B,
            ..ViolationRecord::default()
        }));
        assert!(ring.try_push(ViolationRecord {
            code: ViolationCode::DataRace,
            pc: ADDR_A,
            addr: ADDR_B,
            ..ViolationRecord::default()
        }));
        let mut taint_hits = 0usize;
        let mut san_hits = 0usize;
        while let Some(rec) = ring.try_pop() {
            if rec.code == ViolationCode::TaintSink {
                taint_hits += 1;
            } else {
                san_hits += 1;
            }
        }
        assert_eq!(taint_hits, 1);
        assert_eq!(san_hits, 1);
    }

    #[test]
    fn lsan_excludes_heap_arena_so_cycles_and_self_refs_are_reported() {
        use crate::session::ProjectSession;
        use gndli_emu::{AllocPolicy, PagePerm};
        use gndli_sleigh::CompileConfig;
        const STACK_BASE: u64 = 0x7000_0000;
        const CHUNK_SIZE: u64 = 32;
        const SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x0 size=8 [ pc sp r0 ];
define token opbyte (8)
    op = (0,7)
;
:nop is op=0x90 { }
"#;
        let isa = ProjectSession::new()
            .load_isa_slaspec_str("lsan-toy", SLASPEC, CompileConfig::default())
            .expect("isa");
        let space = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        emu.mmu_mut()
            .map_range(
                Address::new(space, STACK_BASE),
                PAGE_SIZE as u64,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map stack");

        let mut router = AllocHookRouter::new(AllocWireConfig {
            policy: AllocPolicy::Redzone,
            space,
            ..AllocWireConfig::default()
        })
        .expect("router");
        let live_ptr = router
            .allocator_mut()
            .malloc(emu.mmu_mut(), CHUNK_SIZE)
            .expect("live");
        let cycle_a = router
            .allocator_mut()
            .malloc(emu.mmu_mut(), CHUNK_SIZE)
            .expect("cycle_a");
        let cycle_b = router
            .allocator_mut()
            .malloc(emu.mmu_mut(), CHUNK_SIZE)
            .expect("cycle_b");
        let self_ptr = router
            .allocator_mut()
            .malloc(emu.mmu_mut(), CHUNK_SIZE)
            .expect("self");

        // Anchor `live_ptr` on the non-heap stack page; connect leaked cycle & self-ref inside heap.
        emu.mmu_mut()
            .write_bytes(Address::new(space, STACK_BASE), &live_ptr.to_le_bytes())
            .expect("write live");
        emu.mmu_mut()
            .write_bytes(Address::new(space, cycle_a), &cycle_b.to_le_bytes())
            .expect("write cycle_a");
        emu.mmu_mut()
            .write_bytes(Address::new(space, cycle_b), &cycle_a.to_le_bytes())
            .expect("write cycle_b");
        emu.mmu_mut()
            .write_bytes(Address::new(space, self_ptr), &self_ptr.to_le_bytes())
            .expect("write self");
        emu.install_alloc_router(router);

        let obs = collect_emu_obs(
            &mut emu,
            &EmuObsCollectInput {
                isa: isa.info(),
                space,
                taint_enabled: false,
                sink_regs: &[],
                sink_mem: &[],
                user_sanitizer: None,
                enable_lsan: true,
                sanitizer_trap: None,
            },
        );
        let joined = obs.sanitizer_reports.join("\n");
        assert_eq!(obs.sanitizer_findings, 3, "reports={joined}");
        assert!(joined.contains(&format!("{cycle_a:#x}")), "{joined}");
        assert!(joined.contains(&format!("{cycle_b:#x}")), "{joined}");
        assert!(joined.contains(&format!("{self_ptr:#x}")), "{joined}");
        assert!(!joined.contains(&format!("{live_ptr:#x}")), "{joined}");
    }

    #[test]
    fn violation_ring_overflow_is_always_visible_in_sanitizer_reports() {
        use crate::session::ProjectSession;
        use gndli_sleigh::CompileConfig;
        const PUSH_COUNT: usize = 2_000;
        const RING_CAP: usize = 1_024;
        const SLASPEC: &str = r#"
define endian=little;
define alignment=1;
define space ram type=ram_space size=8 default;
define space register type=register_space size=4;
define register offset=0x0 size=8 [ pc sp r0 ];
define token opbyte (8)
    op = (0,7)
;
:nop is op=0x90 { }
"#;
        let isa = ProjectSession::new()
            .load_isa_slaspec_str("ring-toy", SLASPEC, CompileConfig::default())
            .expect("isa");
        let space = isa.info().default_space;
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        ensure_violation_ring(&mut emu);
        let ring = emu
            .extras()
            .and_then(|e| e.violation_ring.clone())
            .expect("ring");
        for i in 0..PUSH_COUNT {
            let _ok = ring.try_push(ViolationRecord {
                code: ViolationCode::UndefinedBehavior,
                pc: i as u64,
                addr: 0,
                ..ViolationRecord::default()
            });
        }
        let obs = collect_emu_obs(
            &mut emu,
            &EmuObsCollectInput {
                isa: isa.info(),
                space,
                taint_enabled: false,
                sink_regs: &[],
                sink_mem: &[],
                user_sanitizer: None,
                enable_lsan: false,
                sanitizer_trap: None,
            },
        );
        assert_eq!(obs.sanitizer_findings, RING_CAP);
        assert_eq!(obs.violation_ring_dropped, (PUSH_COUNT - RING_CAP) as u64);
        assert_eq!(obs.sanitizer_reports.len(), MAX_SANITIZER_REPORTS);
        let last = obs.sanitizer_reports.last().expect("last report");
        assert!(
            last.contains("ViolationRing overflow") && last.contains("976"),
            "last={last}"
        );
    }

    #[test]
    fn shared_and_composite_injectors_forward_insn_start_and_arith() {
        let suite = Arc::new(Mutex::new(UserSanitizerSuite {
            tsan: None,
            ubsan: Some(UbsanChecker::new()),
            cxx_eh: None,
            active_tid: DEFAULT_EMU_TID,
        }));
        let pc = Address::new(gndli_core::DEFAULT_RAM_SPACE, 0x4010);
        let decoded = DecodedInst {
            addr: pc,
            len: 1,
            mnemonic: "nop".to_string(),
            operands_text: String::new(),
            ops: Vec::new(),
            delay_slot_bytes: 0,
            next_context: gndli_sleigh::ContextState::default(),
            context_commits: Vec::new(),
        };
        let spec = "define endian=little;\ndefine alignment=1;\ndefine space ram type=ram_space size=8 default;\ndefine space register type=register_space size=4;\ndefine register offset=0x0 size=8 [ pc sp ];\ndefine token opbyte (8) op=(0,7);\n:nop is op=0x90 { }\n";
        let isa = crate::ProjectSession::new()
            .load_isa_slaspec_str("inj-toy", spec, gndli_sleigh::CompileConfig::default())
            .expect("isa");
        let cpu = CpuState::new(isa.info());
        let mut comp = CompositeCodeInjector::new(
            Box::new(SharedUserSanitizer(Arc::clone(&suite))),
            Box::new(UserSanitizerSuite::default()),
        );
        assert!(comp.is_active());
        comp.on_insn_start(pc, &decoded, &cpu);
        comp.on_mem_read(Address::new(gndli_core::DEFAULT_RAM_SPACE, 0), 4);
        comp.on_arith(pc, PcodeOp::IntDiv, 10, 0, 4);
        let findings = suite.lock().expect("lock").all_findings();
        assert!(findings.len() >= 2, "findings={findings:?}");
        assert!(findings.iter().all(|f| f.pc == 0x4010), "{findings:?}");
    }
}
