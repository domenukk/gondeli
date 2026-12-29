//! Deterministic in-memory coverage-guided fuzzing harness backed by [`gndli_system::FuzzDriver`].

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{CpuState, EmuExit, Emulator, PAGE_MASK, PAGE_SIZE, PagePerm, ShadowCallStack};
use gndli_jit::{JitConfig, JitEngine};
use gndli_system::{
    DEFAULT_CMPLOG_CAPACITY, DEFAULT_COVERAGE_MAP_SIZE, FuzzDriver, FuzzOutcome, InputTarget,
};
use serde::{Deserialize, Serialize};

use crate::codec::{encode_hex, format_hex_addr};
use crate::error::AgentError;
use crate::session::SessionInner;
use crate::session_emu::{EmuRunRequest, populate_emu_from_request, resolve_emu_isa};

/// Default scratch input address when `--input-at` is not specified.
const DEFAULT_FUZZ_INPUT_ADDR: u64 = 0x0000_0000_7000_0000;

/// Maximum input payload length per iteration (`64 KiB`).
const MAX_FUZZ_INPUT_LEN: usize = 65_536;

/// Maximum retained interesting corpus entries.
const MAX_CORPUS_LEN: usize = 1_024;

/// Maximum retained crash/sanitizer samples.
const MAX_CRASH_SAMPLES: usize = 16;

/// Request configuration for [`crate::ProjectSession::fuzz_run`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct FuzzRunRequest {
    /// Entry-point virtual address (defaults to image entry point).
    pub entry: Option<u64>,
    /// Optional stop/breakpoint virtual addresses terminating each iteration cleanly.
    pub stop_at: Vec<u64>,
    /// Guest RAM address where each mutated input is written (auto-mapped when omitted).
    pub input_at: Option<u64>,
    /// Maximum byte length of each mutated input (default `64`, capped at `65_536`).
    pub input_max_len: usize,
    /// Maximum number of fuzzing iterations (default `1_000`, capped at `1_000_000`).
    pub max_iters: u64,
    /// Per-iteration instruction budget (default `10_000`, capped at `1_000_000`).
    pub max_insns_per_iter: u64,
    /// Deterministic PRNG seed (default `0x676e_646c_695f_667a`).
    pub seed: u64,
    /// When `true`, execute via [`JitEngine`] (forbidden in `--secure` mode).
    pub use_jit: bool,
    /// Optional `GNDLSNP1` snapshot file to restore before fuzzing (start-from-anywhere).
    #[serde(default)]
    pub from_snapshot: Option<PathBuf>,
    /// Optional PC override applied immediately before capturing the reset snapshot.
    #[serde(default)]
    pub at: Option<u64>,
    /// Optional PC to warm-run up to before capturing the reset snapshot.
    #[serde(default)]
    pub run_until: Option<u64>,
    /// Optional guest register name updated with each injected input length.
    #[serde(default)]
    pub input_len_reg: Option<String>,
    /// Enable CmpLog-guided mutation hints (default `true`).
    #[serde(default = "default_true")]
    pub enable_cmplog: bool,
    /// Enable corpus splice/crossover mutations (default `true`).
    #[serde(default = "default_true")]
    pub enable_splice: bool,
    /// Stop as soon as the first crash/sanitizer outcome is recorded (default `false`).
    #[serde(default)]
    pub stop_on_first_crash: bool,
}

const fn default_true() -> bool {
    true
}

impl Default for FuzzRunRequest {
    fn default() -> Self {
        Self {
            entry: None,
            stop_at: Vec::new(),
            input_at: None,
            input_max_len: 64,
            max_iters: 1_000,
            max_insns_per_iter: 10_000,
            seed: 0x676e_646c_695f_667a,
            use_jit: false,
            from_snapshot: None,
            at: None,
            run_until: None,
            input_len_reg: None,
            enable_cmplog: true,
            enable_splice: true,
            stop_on_first_crash: false,
        }
    }
}

/// Recorded crash or sanitizer-triggering fuzzing input.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzCrashSample {
    /// Zero-based iteration index.
    pub iter: u64,
    /// Lowercase hexadecimal input bytes.
    pub input_hex: String,
    /// Outcome kind (`crash` or `sanitizer`).
    pub outcome: String,
    /// Faulting guest address (hex).
    pub addr: String,
    /// Human-readable fault detail.
    pub detail: String,
}

/// Summary returned by [`crate::ProjectSession::fuzz_run`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuzzRunSummary {
    /// Total iterations executed.
    pub iters: u64,
    /// Seed used for deterministic mutation.
    pub seed: u64,
    /// Guest entry address used (hex).
    pub entry: String,
    /// Guest input injection address used (hex).
    pub input_at: String,
    /// Total unique coverage edges discovered.
    pub unique_edges: usize,
    /// Total crash outcomes.
    pub crashes: u64,
    /// Total timeout outcomes.
    pub timeouts: u64,
    /// Total sanitizer trap outcomes.
    pub sanitizers: u64,
    /// Cumulative retired instructions.
    pub total_insns: u64,
    /// Final corpus entry count.
    pub corpus_len: usize,
    /// Whether JIT execution was used.
    pub jit_used: bool,
    /// Up to 16 distinct crash/sanitizer samples.
    pub samples: Vec<FuzzCrashSample>,
}

/// Simple deterministic `xorshift64*` PRNG (zero OS RNG, reproducible across runs).
struct Rng64(u64);

impl Rng64 {
    const fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    const fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    const fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Execute a bounded deterministic coverage-guided fuzzing campaign against the active session.
pub(crate) fn run_fuzz(
    inner: &mut SessionInner,
    req: &FuzzRunRequest,
) -> Result<FuzzRunSummary, AgentError> {
    if req.use_jit {
        inner.sandbox_mode.check_jit()?;
    }
    let isa = resolve_emu_isa(inner, None)?;
    let space = isa.info().default_space;
    let max_len = req.input_max_len.clamp(1, MAX_FUZZ_INPUT_LEN);
    let max_iters = req.max_iters.min(1_000_000);
    let max_insns = req.max_insns_per_iter.clamp(1, 1_000_000);

    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    let base_req = EmuRunRequest {
        entry: req.entry,
        max_insns,
        reset: true,
        linux_user: Some(true),
        ..EmuRunRequest::default()
    };
    let _env = populate_emu_from_request(inner, &mut emu, &isa, &base_req)?;
    if let Some(ref snap_path) = req.from_snapshot {
        load_gndlsnp1_into(snap_path, &mut emu, inner.sandbox_mode)?;
        if let Some(entry_override) = req.entry {
            emu.cpu_mut().halted = false;
            emu.set_pc(Address::new(space, entry_override));
        }
    }
    if let Some(until_pc) = req.run_until {
        let target_bp = Address::new(space, until_pc);
        let had_bp = emu.has_breakpoint(target_bp);
        emu.add_breakpoint(target_bp);
        let exit = emu.run(max_insns);
        if !had_bp {
            let _rem = emu.remove_breakpoint(target_bp);
        }
        if !matches!(exit, EmuExit::Breakpoint(addr) if addr.offset == until_pc) {
            return Err(AgentError::InvalidArgument(format!(
                "fuzz --run-until {until_pc:#x} stopped early with {exit}"
            )));
        }
    }
    if let Some(at_pc) = req.at {
        emu.cpu_mut().halted = false;
        emu.set_pc(Address::new(space, at_pc));
    }
    let entry_pc = emu.pc().offset;

    for &bp in &req.stop_at {
        emu.add_breakpoint(Address::new(space, bp));
    }

    let input_addr = req.input_at.unwrap_or(DEFAULT_FUZZ_INPUT_ADDR);
    let page_base = input_addr & !PAGE_MASK;
    let page_end = input_addr
        .saturating_add(max_len as u64)
        .div_ceil(PAGE_SIZE as u64)
        .saturating_mul(PAGE_SIZE as u64);
    let page_len = page_end.saturating_sub(page_base).max(PAGE_SIZE as u64);
    let mut probe = [0u8; 1];
    if emu
        .mmu_mut()
        .read_bytes(Address::new(space, input_addr), &mut probe)
        .is_err()
    {
        emu.mmu_mut()
            .map_range(
                Address::new(space, page_base),
                page_len,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
    }

    let target = InputTarget::Memory {
        addr: input_addr,
        max_len,
        len_reg: req.input_len_reg.clone(),
        zero_terminate: false,
    };
    let mut driver = FuzzDriver::from_emulator(
        &mut emu,
        target,
        max_insns,
        DEFAULT_COVERAGE_MAP_SIZE,
        DEFAULT_CMPLOG_CAPACITY,
    );
    let mut jit = if req.use_jit {
        Some(JitEngine::new(JitConfig::default())?)
    } else {
        None
    };

    let mut rng = Rng64::new(req.seed);
    let mut corpus: Vec<Vec<u8>> = vec![vec![0u8; 4.min(max_len)], vec![0x41u8; 8.min(max_len)]];
    let mut samples = Vec::new();
    let mut seen_crash_keys = gndli_core::new_fast_set();
    let mut buf = Vec::with_capacity(max_len);

    for iter in 0..max_iters {
        buf.clear();
        if (iter as usize) < corpus.len() {
            buf.extend_from_slice(&corpus[iter as usize]);
        } else {
            let pick = rng.next_usize(corpus.len());
            buf.extend_from_slice(&corpus[pick]);
            let cmplog_slice: &[gndli_system::CmpLogEntry] = if req.enable_cmplog {
                driver.last_cmplog()
            } else {
                &[]
            };
            mutate_input(
                &mut buf,
                &corpus,
                cmplog_slice,
                req.enable_splice,
                max_len,
                &mut rng,
            );
        }

        let res = match jit.as_mut() {
            Some(j) => driver.run_one_jit(&mut emu, j, &buf)?,
            None => driver.run_one(&mut emu, &buf)?,
        };

        if res.new_edges > 0 && corpus.len() < MAX_CORPUS_LEN {
            corpus.push(buf.clone());
        }
        let is_crash = matches!(
            res.outcome,
            FuzzOutcome::Crash { .. } | FuzzOutcome::Sanitizer { .. }
        );
        if samples.len() < MAX_CRASH_SAMPLES {
            match res.outcome {
                FuzzOutcome::Crash { addr, detail } => {
                    if seen_crash_keys.insert(("crash", addr)) {
                        samples.push(FuzzCrashSample {
                            iter,
                            input_hex: encode_hex(&buf),
                            outcome: "crash".to_string(),
                            addr: format_hex_addr(addr),
                            detail,
                        });
                    }
                }
                FuzzOutcome::Sanitizer { kind, addr, detail } => {
                    if seen_crash_keys.insert(("sanitizer", addr)) {
                        samples.push(FuzzCrashSample {
                            iter,
                            input_hex: encode_hex(&buf),
                            outcome: format!("sanitizer:{kind:?}"),
                            addr: format_hex_addr(addr),
                            detail,
                        });
                    }
                }
                FuzzOutcome::Ok
                | FuzzOutcome::Halted
                | FuzzOutcome::Timeout
                | FuzzOutcome::Unmodeled { .. } => {}
            }
        }
        if is_crash && req.stop_on_first_crash {
            break;
        }
    }

    let stats = *driver.stats();
    Ok(FuzzRunSummary {
        iters: stats.executions,
        seed: req.seed,
        entry: format_hex_addr(entry_pc),
        input_at: format_hex_addr(input_addr),
        unique_edges: stats.unique_edges,
        crashes: stats.crashes,
        timeouts: stats.timeouts,
        sanitizers: stats.sanitizers,
        total_insns: stats.total_insns,
        corpus_len: corpus.len(),
        jit_used: req.use_jit,
        samples,
    })
}

fn mutate_input(
    buf: &mut Vec<u8>,
    corpus: &[Vec<u8>],
    cmplog: &[gndli_system::CmpLogEntry],
    enable_splice: bool,
    max_len: usize,
    rng: &mut Rng64,
) {
    const INTERESTING_U8: &[u8] = &[0x00, 0x01, 0x10, 0x20, 0x40, 0x7f, 0x80, 0xff];
    let ops = 1 + rng.next_usize(4);
    for _ in 0..ops {
        if buf.is_empty() {
            buf.push((rng.next_u64() & 0xff) as u8);
            continue;
        }
        match rng.next_usize(7) {
            0 => {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= 1u8 << (rng.next_u64() & 7);
            }
            1 => {
                let idx = rng.next_usize(buf.len());
                buf[idx] = (rng.next_u64() & 0xff) as u8;
            }
            2 => {
                let idx = rng.next_usize(buf.len());
                let delta = ((rng.next_u64() % 9) as i16 - 4) as i8;
                buf[idx] = buf[idx].wrapping_add_signed(delta);
            }
            3 => {
                let idx = rng.next_usize(buf.len());
                buf[idx] = INTERESTING_U8[rng.next_usize(INTERESTING_U8.len())];
            }
            4 if buf.len() < max_len => {
                let idx = rng.next_usize(buf.len() + 1);
                buf.insert(idx, (rng.next_u64() & 0xff) as u8);
            }
            5 if buf.len() > 1 => {
                let idx = rng.next_usize(buf.len());
                let _rem = buf.remove(idx);
            }
            _ => {
                if !cmplog.is_empty() && rng.next_u64() & 1 == 0 {
                    let entry = cmplog[rng.next_usize(cmplog.len())];
                    let w = (entry.width as usize).clamp(1, 8).min(buf.len());
                    let lhs = &entry.lhs.to_le_bytes()[..w];
                    let rhs = &entry.rhs.to_le_bytes()[..w];
                    if let Some(pos) = buf.windows(w).position(|win| win == lhs) {
                        buf[pos..pos + w].copy_from_slice(rhs);
                    } else if let Some(pos) = buf.windows(w).position(|win| win == rhs) {
                        buf[pos..pos + w].copy_from_slice(lhs);
                    }
                } else if enable_splice && corpus.len() > 1 {
                    let other = &corpus[rng.next_usize(corpus.len())];
                    if !other.is_empty() {
                        let cut_a = rng.next_usize(buf.len());
                        let cut_b = rng.next_usize(other.len());
                        buf.truncate(cut_a);
                        let room = max_len.saturating_sub(buf.len());
                        let take = (other.len() - cut_b).min(room);
                        buf.extend_from_slice(&other[cut_b..cut_b + take]);
                    }
                }
            }
        }
    }
}

const SNAPSHOT_MAGIC: &[u8; 8] = b"GNDLSNP1";
const SNAPSHOT_VERSION: u32 = 1;
const SNAPSHOT_TAG_LEN: usize = 32;
const MAX_SNAPSHOT_BYTES: usize = 128 * 1024 * 1024;

#[derive(Deserialize)]
struct GndlSnapshotRegion {
    space: u16,
    addr: u64,
    perm_bits: u8,
    bytes: Vec<u8>,
}

#[derive(Deserialize)]
struct GndlSnapshotPayload {
    cpu: CpuState,
    shadow_stack: ShadowCallStack,
    regions: Vec<GndlSnapshotRegion>,
}

fn load_gndlsnp1_into(
    path: &Path,
    emu: &mut Emulator,
    sandbox: crate::sandbox::SandboxMode,
) -> Result<(), AgentError> {
    let raw = crate::session::read_regular_file_bounded_checked(path, MAX_SNAPSHOT_BYTES, sandbox)?;
    let header_len = SNAPSHOT_MAGIC.len() + 4;
    if raw.len() < header_len + SNAPSHOT_TAG_LEN {
        return Err(AgentError::InvalidArgument(
            "snapshot file truncated".to_string(),
        ));
    }
    let (data, tag) = raw.split_at(raw.len() - SNAPSHOT_TAG_LEN);
    if &data[..SNAPSHOT_MAGIC.len()] != SNAPSHOT_MAGIC {
        return Err(AgentError::InvalidArgument(
            "invalid snapshot magic (expected GNDLSNP1)".to_string(),
        ));
    }
    let mut ver_bytes = [0u8; 4];
    ver_bytes.copy_from_slice(&data[SNAPSHOT_MAGIC.len()..header_len]);
    let ver = u32::from_le_bytes(ver_bytes);
    if ver != SNAPSHOT_VERSION {
        return Err(AgentError::InvalidArgument(format!(
            "unsupported snapshot version {ver}"
        )));
    }
    if blake3::hash(data).as_bytes() != tag {
        return Err(AgentError::InvalidArgument(
            "snapshot BLAKE3 checksum mismatch".to_string(),
        ));
    }
    let (payload, trailing): (GndlSnapshotPayload, &[u8]) =
        postcard::take_from_bytes(&data[header_len..]).map_err(|e| {
            AgentError::InvalidArgument(format!("failed to decode snapshot payload: {e}"))
        })?;
    if !trailing.is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "snapshot payload has {} trailing byte(s)",
            trailing.len()
        )));
    }
    for reg in payload.regions {
        let perm = PagePerm::from_bits_truncate(reg.perm_bits) | PagePerm::INIT;
        let base = Address::new(AddressSpaceId(reg.space), reg.addr);
        emu.mmu_mut()
            .map_range(base, reg.bytes.len().max(1) as u64, perm)
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        if !reg.bytes.is_empty() {
            emu.mmu_mut()
                .write_bytes_raw(base, &reg.bytes, true)
                .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        }
    }
    *emu.cpu_mut() = payload.cpu;
    *emu.shadow_stack_mut() = payload.shadow_stack;
    Ok(())
}
