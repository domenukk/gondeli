//! Minimal real full-system kernel boot runner for `gndli-system` (used by `eval/bench_fullsys.py`).

#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), String> {
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    host::run().map_err(|msg| format!("sys_boot error: {msg}"))
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    use std::collections::VecDeque;
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use gndli_core::Address;
    use gndli_emu::{CodeInjector, CpuState};
    use gndli_sleigh::{CompiledIsa, DecodedInst, LanguageRegistry};
    use gndli_system::{
        ChipId, Machine, PrivGuard, SbiConsoleLog, SysExit, VirtualTimeDomain,
        aarch64_virt_el2_with_ram, aarch64_virt_map, aarch64_virt_with_ram, arm_virt_map,
        arm_virt_with_ram, load_aarch64_linux, load_arm_linux, load_riscv64_linux,
        load_x86_64_linux, read_pl011_tx, read_uart16550_tx, read_x86_com1_tx, riscv64_virt_map,
        riscv64_virt_with_ram, x86_64_pc_with_ram,
    };

    struct Args {
        arch: String,
        kernel: PathBuf,
        initrd: Option<PathBuf>,
        cmdline: Option<String>,
        sleigh_dir: PathBuf,
        cache_dir: PathBuf,
        block_cache_dir: Option<PathBuf>,
        ram_mib: u64,
        max_steps: u64,
        quantum_insns: u64,
        use_jit: bool,
        t1_thresh: Option<u64>,
        t2_thresh: Option<u64>,
        no_t2: bool,
        arena_mib: usize,
        fast_priv: bool,
        stop_marker: Option<String>,
        stop_pc: Option<u64>,
        out_serial: Option<PathBuf>,
        json: bool,
        trace_mmio: bool,
    }

    fn parse_args() -> Result<Args, String> {
        let mut arch = None;
        let mut kernel = None;
        let mut initrd = None;
        let mut cmdline = None;
        let mut sleigh_dir = None;
        let mut cache_dir = PathBuf::from("/tmp/gndli_sys_boot_isa_cache");
        let mut block_cache_dir = None;
        let mut ram_mib = 256u64;
        let mut max_steps = 50_000_000u64;
        let mut quantum_insns = 50_000u64;
        let mut use_jit = false;
        let mut t1_thresh = None;
        let mut t2_thresh = None;
        let mut no_t2 = false;
        let mut arena_mib = 32usize;
        let mut fast_priv = false;
        let mut stop_marker = None;
        let mut stop_pc = None;
        let mut out_serial = None;
        let mut json = false;
        let mut trace_mmio = false;
        let mut it = env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
            match arg.as_str() {
                "--arch" => arch = Some(next()?),
                "--kernel" => kernel = Some(PathBuf::from(next()?)),
                "--initrd" => initrd = Some(PathBuf::from(next()?)),
                "--cmdline" => cmdline = Some(next()?),
                "--sleigh-dir" => sleigh_dir = Some(PathBuf::from(next()?)),
                "--cache-dir" => cache_dir = PathBuf::from(next()?),
                "--block-cache" => block_cache_dir = Some(PathBuf::from(next()?)),
                "--ram-mib" => {
                    ram_mib = next()?.parse().map_err(|e| format!("bad --ram-mib: {e}"))?;
                }
                "--max-steps" => {
                    max_steps = next()?
                        .parse()
                        .map_err(|e| format!("bad --max-steps: {e}"))?;
                }
                "--quantum-insns" => {
                    quantum_insns = next()?
                        .parse()
                        .map_err(|e| format!("bad --quantum-insns: {e}"))?;
                }
                "--jit" => use_jit = true,
                "--t1-thresh" => {
                    t1_thresh = Some(
                        next()?
                            .parse()
                            .map_err(|e| format!("bad --t1-thresh: {e}"))?,
                    );
                }
                "--t2-thresh" => {
                    t2_thresh = Some(
                        next()?
                            .parse()
                            .map_err(|e| format!("bad --t2-thresh: {e}"))?,
                    );
                }
                "--no-t2" => no_t2 = true,
                "--arena-mib" => {
                    arena_mib = next()?
                        .parse()
                        .map_err(|e| format!("bad --arena-mib: {e}"))?;
                }
                "--fast-priv" => fast_priv = true,
                "--stop-marker" => stop_marker = Some(next()?),
                "--stop-pc" => {
                    let s = next()?;
                    let hex = s.strip_prefix("0x").unwrap_or(&s);
                    stop_pc = Some(
                        u64::from_str_radix(hex, 16).map_err(|e| format!("bad --stop-pc: {e}"))?,
                    );
                }
                "--out-serial" => out_serial = Some(PathBuf::from(next()?)),
                "--json" => json = true,
                "--trace-mmio" => trace_mmio = true,
                other => return Err(format!("unknown argument `{other}`")),
            }
        }
        let sleigh_dir = sleigh_dir
            .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR").map(PathBuf::from))
            .or_else(|| env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from))
            .ok_or_else(|| "set --sleigh-dir or GONDELI_GHIDRA_SLA_DIR".to_string())?;
        Ok(Args {
            arch: arch.ok_or_else(|| "missing --arch".to_string())?,
            kernel: kernel.ok_or_else(|| "missing --kernel".to_string())?,
            initrd,
            cmdline,
            sleigh_dir,
            cache_dir,
            block_cache_dir,
            ram_mib: ram_mib.max(16),
            max_steps: max_steps.max(1),
            quantum_insns: quantum_insns.max(1),
            use_jit,
            t1_thresh,
            t2_thresh,
            no_t2,
            arena_mib: arena_mib.max(4),
            fast_priv,
            stop_marker,
            stop_pc,
            out_serial,
            json,
            trace_mmio,
        })
    }

    fn load_isa(args: &Args, lang: &str, cspec: Option<&str>) -> Result<Arc<CompiledIsa>, String> {
        let isa = LanguageRegistry::load_or_refresh_cached(
            &args.sleigh_dir,
            &args.cache_dir,
            lang,
            cspec,
        )
        .map_err(|e| format!("load ISA `{lang}`: {e}"))?
        .with_hot_isa(true);
        Ok(Arc::new(isa))
    }

    fn vm_hwm_mib() -> f64 {
        let Ok(txt) = fs::read_to_string("/proc/self/status") else {
            return 0.0;
        };
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .map_or(0.0, |s| s.parse().unwrap_or(0.0));
                return (kb / 1024.0 * 10.0).round() / 10.0;
            }
        }
        0.0
    }

    fn serial_len(arch: &str, machine: &Machine, sbi: Option<&SbiConsoleLog>) -> usize {
        match arch {
            "aarch64" | "aarch64-el2" => machine
                .chip(ChipId(0))
                .and_then(|c| {
                    c.bus()
                        .device_as::<gndli_system::periph::Pl011Uart>(aarch64_virt_map::UART_BASE)
                })
                .map_or(0, |u| u.tx_bytes().len()),
            "arm" => machine
                .chip(ChipId(0))
                .and_then(|c| {
                    c.bus()
                        .device_as::<gndli_system::periph::Pl011Uart>(arm_virt_map::UART_BASE)
                })
                .map_or(0, |u| u.tx_bytes().len()),
            "riscv64" => {
                let u = machine
                    .chip(ChipId(0))
                    .and_then(|c| {
                        c.bus().device_as::<gndli_system::periph::Uart16550>(
                            riscv64_virt_map::UART_BASE,
                        )
                    })
                    .map_or(0, |u| u.tx_bytes().len());
                let s = sbi.map_or(0, |log| match log.lock() {
                    Ok(g) => g.len(),
                    Err(_p) => 0,
                });
                u + s
            }
            "x86_64" => machine
                .chip(ChipId(0))
                .and_then(|c| c.io_ports().cloned())
                .map_or(0, |r| match r.lock() {
                    Ok(g) => g.com1_tx_len(),
                    Err(_p) => 0,
                }),
            _ => 0,
        }
    }

    fn collect_serial(arch: &str, machine: &Machine, sbi: Option<&SbiConsoleLog>) -> String {
        match arch {
            "aarch64" | "aarch64-el2" => {
                read_pl011_tx(machine, ChipId(0), aarch64_virt_map::UART_BASE).unwrap_or_default()
            }
            "arm" => read_pl011_tx(machine, ChipId(0), arm_virt_map::UART_BASE).unwrap_or_default(),
            "riscv64" => {
                let mut s = read_uart16550_tx(machine, ChipId(0), riscv64_virt_map::UART_BASE)
                    .unwrap_or_default();
                if let Some(log) = sbi
                    && let Ok(g) = log.lock()
                    && !g.is_empty()
                {
                    let sbi_str = String::from_utf8_lossy(&g);
                    s = format!("{sbi_str}{s}");
                }
                s
            }
            "x86_64" => read_x86_com1_tx(machine, ChipId(0)).unwrap_or_default(),
            _ => String::new(),
        }
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
        out
    }

    fn hex_bytes(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args()?;
        let t_total = Instant::now();
        let kernel = fs::read(&args.kernel).map_err(|e| format!("read kernel: {e}"))?;
        let initrd = match &args.initrd {
            Some(p) => Some(fs::read(p).map_err(|e| format!("read initrd: {e}"))?),
            None => None,
        };
        let ram_size = args.ram_mib * 1024 * 1024;
        let mut sbi_log: Option<SbiConsoleLog> = None;

        let (mut machine, boot_info) = match args.arch.as_str() {
            "aarch64" | "aarch64-el2" => {
                let isa = load_isa(&args, "AARCH64:LE:64:v8A", Some("default"))?;
                let el2 = args.arch == "aarch64-el2";
                let mut m = if el2 {
                    aarch64_virt_el2_with_ram(isa, ram_size)
                } else {
                    aarch64_virt_with_ram(isa, ram_size)
                }
                .map_err(|e| format!("init aarch64_virt: {e}"))?;
                let cmd = args
                    .cmdline
                    .as_deref()
                    .unwrap_or("console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init panic=-1");
                let bi = load_aarch64_linux(
                    &mut m,
                    &kernel,
                    cmd,
                    initrd.as_deref(),
                    aarch64_virt_map::RAM_BASE,
                    ram_size,
                    el2,
                )
                .map_err(|e| format!("load aarch64 linux: {e}"))?;
                (m, bi)
            }
            "riscv64" => {
                let isa = load_isa(&args, "RISCV:LE:64:default", Some("gcc"))?;
                let mut m = riscv64_virt_with_ram(isa, ram_size)
                    .map_err(|e| format!("init riscv64_virt: {e}"))?;
                let cmd = args
                    .cmdline
                    .as_deref()
                    .unwrap_or("console=ttyS0 earlycon=sbi rdinit=/init panic=-1");
                let (bi, log) = load_riscv64_linux(
                    &mut m,
                    &kernel,
                    cmd,
                    initrd.as_deref(),
                    riscv64_virt_map::RAM_BASE,
                    ram_size,
                )
                .map_err(|e| format!("load riscv64 linux: {e}"))?;
                sbi_log = Some(log);
                (m, bi)
            }
            "x86_64" => {
                let isa = load_isa(&args, "x86:LE:64:default", Some("gcc"))?;
                let mut m = x86_64_pc_with_ram(isa, ram_size)
                    .map_err(|e| format!("init x86_64_pc: {e}"))?;
                let cmd = args.cmdline.as_deref().unwrap_or(
                    "console=ttyS0 earlyprintk=serial,ttyS0,115200 rdinit=/init panic=-1",
                );
                let bi = load_x86_64_linux(&mut m, &kernel, cmd, initrd.as_deref(), ram_size)
                    .map_err(|e| format!("load x86_64 linux: {e}"))?;
                (m, bi)
            }
            "arm" => {
                let isa = load_isa(&args, "ARM:LE:32:v7", Some("default"))?;
                let mut m =
                    arm_virt_with_ram(isa, ram_size).map_err(|e| format!("init arm_virt: {e}"))?;
                let cmd = args
                    .cmdline
                    .as_deref()
                    .unwrap_or("console=ttyAMA0 earlycon=pl011,0x09000000 rdinit=/init panic=-1");
                let bi = load_arm_linux(
                    &mut m,
                    &kernel,
                    cmd,
                    initrd.as_deref(),
                    arm_virt_map::RAM_BASE,
                    ram_size,
                )
                .map_err(|e| format!("load arm linux: {e}"))?;
                (m, bi)
            }
            other => {
                return Err(format!(
                    "unsupported --arch `{other}` (expected aarch64|aarch64-el2|arm|riscv64|x86_64)"
                ));
            }
        };

        let clock_hz = machine
            .chip(ChipId(0))
            .map_or(100_000_000, |c| c.clock_hz());
        let q_ps = VirtualTimeDomain::cycles_to_ps(args.quantum_insns, clock_hz).max(1);
        machine
            .time_mut()
            .set_quantum_ps(q_ps)
            .map_err(|e| format!("set quantum: {e}"))?;
        let mut pc_ring: Option<Arc<Mutex<VecDeque<u64>>>> = None;
        if let Some(chip) = machine.chip_mut(ChipId(0)) {
            if args.fast_priv {
                chip.set_priv_guard(PrivGuard::disabled());
            }
            if args.use_jit {
                // Full-system Linux boot touches tens of thousands of cold init blocks: raise the
                // deterministic Tier-2 Cranelift threshold so only genuinely hot loops pay T2
                // compile latency while Tier-1 baseline handles warm boot code quickly.
                let jcfg = gndli_jit::JitConfig {
                    arena_bytes: args.arena_mib.saturating_mul(1024 * 1024),
                    policy: gndli_jit::TierPolicy::Deterministic {
                        t1_threshold: args.t1_thresh.unwrap_or(4),
                        t2_threshold: args.t2_thresh.unwrap_or(65_536),
                    },
                    enable_t2: !args.no_t2,
                    ..gndli_jit::JitConfig::default()
                };
                chip.set_use_jit_with_config(jcfg)
                    .map_err(|e| format!("enable jit: {e}"))?;
                if let Some(ref bdir) = args.block_cache_dir
                    && let Some(jit) = chip.jit_mut()
                {
                    jit.set_block_cache_dir(bdir)
                        .map_err(|e| format!("enable block cache: {e}"))?;
                }
            }
            if let Some(pc_bp) = args.stop_pc {
                let sp = chip.default_space();
                chip.emu_mut().add_breakpoint(Address::new(sp, pc_bp));
            }
            if args.trace_mmio {
                let ring = Arc::new(Mutex::new(VecDeque::with_capacity(64)));
                chip.set_code_injector(Some(Box::new(PcRingInjector(Arc::clone(&ring)))));
                pc_ring = Some(ring);
            }
        }

        let t_exec = Instant::now();
        let max_quanta = args
            .max_steps
            .div_ceil(args.quantum_insns)
            .max(1)
            .saturating_mul(4);
        let mut quanta_done = 0u64;
        let mut last_exit = SysExit::QuantumLimit;
        let mut marker_hit = false;
        let mut last_serial_len = 0usize;

        while quanta_done < max_quanta {
            if machine
                .chip(ChipId(0))
                .is_some_and(|c| c.emu().icount() >= args.max_steps)
            {
                last_exit = SysExit::QuantumLimit;
                break;
            }
            let now = machine.time().now();
            if let Some(chip) = machine.chip_mut(ChipId(0)) {
                chip.bus_mut()
                    .tick_all(now)
                    .map_err(|e| format!("tick_all: {e}"))?;
                chip.tick_platform(now);
            }
            last_exit = machine
                .step_chip(ChipId(0), args.quantum_insns)
                .map_err(|e| format!("step_chip: {e}"))?;
            let _new_now = machine.time_mut().advance_quantum();
            quanta_done += 1;
            if let Some(ref marker) = args.stop_marker {
                let cur_len = serial_len(&args.arch, &machine, sbi_log.as_ref());
                if cur_len != last_serial_len {
                    last_serial_len = cur_len;
                    let s = collect_serial(&args.arch, &machine, sbi_log.as_ref());
                    if s.contains(marker.as_str()) {
                        marker_hit = true;
                        break;
                    }
                }
            }
            if !matches!(last_exit, SysExit::QuantumLimit) {
                break;
            }
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        if args.block_cache_dir.is_some()
            && let Some(chip) = machine.chip_mut(ChipId(0))
            && let Some(jit) = chip.jit_mut()
        {
            jit.flush_block_cache()
                .map_err(|e| format!("flush block cache: {e}"))?;
        }
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let serial = collect_serial(&args.arch, &machine, sbi_log.as_ref());
        if let Some(ref p) = args.out_serial {
            fs::write(p, serial.as_bytes()).map_err(|e| format!("write serial: {e}"))?;
        }
        let (pc, icount, insn_desc, raw_hex, unmapped_count) =
            if let Some(chip) = machine.chip_mut(ChipId(0)) {
                let pc = chip.emu().pc();
                let ic = chip.emu().icount();
                let ctx = chip.emu().context();
                let desc = match chip.emu_mut().decode_at(pc, ctx) {
                    Ok(d) => format!("{} {}", d.mnemonic, d.operands_text)
                        .trim()
                        .to_string(),
                    Err(e) => format!("<decode err: {e}>"),
                };
                let mut raw = [0u8; 8];
                let _rd = chip.read_ram(pc.offset, &mut raw);
                let um = chip.unmapped_mmio_events().len();
                (pc.offset, ic, desc, hex_bytes(&raw), um)
            } else {
                (0, 0, String::new(), String::new(), 0)
            };
        let mips = if exec_ms > 0.0 {
            (icount as f64) / (exec_ms * 1000.0)
        } else {
            0.0
        };
        let digest = hex_bytes(&machine.state_digest());
        let rss = vm_hwm_mib();
        let no_rwx = gndli_jit::check_no_rwx().is_empty();

        if args.json {
            println!(
                "{{\"arch\":{},\"jit\":{},\"entry_pc\":\"{:#x}\",\"boot_param\":\"{:#x}\",\"exit\":{},\"marker_hit\":{},\"pc\":\"{:#x}\",\"insn\":{},\"raw_bytes\":{},\"icount\":{},\"quanta\":{},\"exec_ms\":{:.3},\"total_ms\":{:.3},\"mips\":{:.3},\"peak_rss_mib\":{:.1},\"no_rwx\":{},\"unmapped_mmio_sites\":{},\"serial_len\":{},\"serial_preview\":{},\"state_digest\":{}}}",
                json_escape(&args.arch),
                args.use_jit,
                boot_info.entry_pc,
                boot_info.boot_param_addr.unwrap_or(0),
                json_escape(&last_exit.to_string()),
                marker_hit,
                pc,
                json_escape(&insn_desc),
                json_escape(&raw_hex),
                icount,
                quanta_done,
                exec_ms,
                total_ms,
                mips,
                rss,
                no_rwx,
                unmapped_count,
                serial.len(),
                json_escape(&serial.chars().take(512).collect::<String>()),
                json_escape(&digest),
            );
        } else {
            println!(
                "arch={} jit={} entry={:#x} exit={} pc={:#x} insn=`{}` bytes={} icount={} exec_ms={:.3} mips={:.2} rss={:.1}MiB serial_len={} digest={}",
                args.arch,
                args.use_jit,
                boot_info.entry_pc,
                last_exit,
                pc,
                insn_desc,
                raw_hex,
                icount,
                exec_ms,
                mips,
                rss,
                serial.len(),
                &digest[..16],
            );
            if let Some(chip) = machine.chip(ChipId(0))
                && let Some(jit) = chip.jit()
            {
                let s = jit.stats();
                let bc = jit.block_cache_stats();
                println!(
                    "  jit t0={} t1={}({}c) t2={}({}c) flushes={} smc={} bail={} l1={}/{} cache={}/{} blk_cache={}/{}({}ins/{}fl)",
                    s.tier0_insns,
                    s.tier1_insns,
                    s.tier1_compiles,
                    s.tier2_insns,
                    s.tier2_compiles,
                    s.flushes,
                    s.smc_invalidations,
                    s.bailouts,
                    s.l1_hits,
                    s.l1_misses,
                    s.cache_hits,
                    s.cache_misses,
                    bc.hits,
                    bc.misses,
                    bc.inserts,
                    bc.shards_flushed,
                );
            }
            if !serial.is_empty() {
                println!("--- SERIAL ---\n{serial}\n--- END SERIAL ---");
            }
            if args.trace_mmio
                && let Some(chip) = machine.chip_mut(ChipId(0))
            {
                let spaces: Vec<String> = chip
                    .emu()
                    .isa_info()
                    .spaces
                    .iter()
                    .map(|s| format!("{:?}:{}({:?})", s.id, s.name, s.kind))
                    .collect();
                println!("  spaces: {}", spaces.join(", "));
                let pc_addr = chip.emu().pc();
                let ctx = chip.emu().context();
                if let Some(ref ring) = pc_ring
                    && let Ok(g) = ring.lock()
                {
                    let pcs: Vec<String> = g.iter().map(|p| format!("{p:#x}")).collect();
                    println!("  last_pcs: {}", pcs.join(" -> "));
                }
                for rname in [
                    "r0",
                    "r1",
                    "r2",
                    "r3",
                    "r4",
                    "r5",
                    "r6",
                    "r7",
                    "r8",
                    "r9",
                    "r10",
                    "r11",
                    "r12",
                    "lr",
                    "cpsr",
                    "spsr",
                    "TB",
                    "x0",
                    "x1",
                    "x2",
                    "x3",
                    "x19",
                    "x20",
                    "x29",
                    "x30",
                    "sp",
                    "currentel",
                    "sctlr_el1",
                    "tcr_el1",
                    "ttbr0_el1",
                    "ttbr1_el1",
                    "vbar_el1",
                    "daif",
                    "spsel",
                    "elr_el1",
                    "spsr_el1",
                    "cntvct_el0",
                    "cntv_ctl_el0",
                    "cntv_cval_el0",
                    "cntv_tval_el0",
                    "cntp_ctl_el0",
                    "a0",
                    "a1",
                    "RAX",
                    "RBX",
                    "RCX",
                    "RDX",
                    "RSI",
                    "RDI",
                    "RSP",
                    "CR0",
                    "CR2",
                    "CR3",
                    "CR4",
                ] {
                    if let Ok(v) = chip.emu().get_reg(rname)
                        && v != 0
                    {
                        println!("  reg {rname} = {v:#x}");
                    }
                }
                if let Ok(d) = chip.emu_mut().decode_at(pc_addr, ctx) {
                    println!("  total_ops: {}", d.ops.len());
                    for (i, op) in d.ops.iter().enumerate() {
                        if matches!(
                            op.op,
                            gndli_sleigh::PcodeOp::CallOther
                                | gndli_sleigh::PcodeOp::Load
                                | gndli_sleigh::PcodeOp::Store
                        ) || i < 4
                        {
                            println!("  op[{i}]: {op:?}");
                        }
                    }
                }
                for ev in chip.unmapped_mmio_events().iter().take(10) {
                    println!("  unmapped_mmio: {ev:?}");
                }
                println!(
                    "  irq_count={} last_irq={:?} wfi={}",
                    chip.irq_count(),
                    chip.last_delivered_irq(),
                    chip.is_waiting_for_irq(),
                );
                if let Some(gic) = chip
                    .bus()
                    .device_as::<gndli_system::periph::GicV3>(aarch64_virt_map::GICD_BASE)
                {
                    println!(
                        "  gic top={:?} pmr={:?} run_prio={:?} p27={:?}/{:?} p30={:?}/{:?} p33={:?}/{:?}",
                        gic.highest_pending(),
                        gic.pmr(),
                        gic.running_priority(),
                        gic.is_pending(27),
                        gic.is_active(27),
                        gic.is_pending(30),
                        gic.is_active(30),
                        gic.is_pending(33),
                        gic.is_active(33),
                    );
                }
                if args.arch == "x86_64"
                    && let Ok(rbx) = chip.emu().get_reg("RBX")
                    && rbx != 0
                {
                    let mut buf = [0u8; 8];
                    if chip
                        .read_ram((rbx as u64).wrapping_add(128), &mut buf)
                        .is_ok()
                    {
                        println!("  [RBX+128] = {:#x}", u64::from_le_bytes(buf));
                    }
                    if chip
                        .read_ram((rbx as u64).wrapping_add(120), &mut buf)
                        .is_ok()
                    {
                        println!("  [RBX+120] = {:#x}", u64::from_le_bytes(buf));
                    }
                    if chip
                        .read_ram((rbx as u64).wrapping_add(152), &mut buf)
                        .is_ok()
                    {
                        let rsp = u64::from_le_bytes(buf);
                        println!("  [RBX+152] = {rsp:#x}");
                        for i in 0..8u64 {
                            if chip.read_ram(rsp.wrapping_add(i * 8), &mut buf).is_ok() {
                                println!("    [RSP+{:#x}] = {:#x}", i * 8, u64::from_le_bytes(buf));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    struct PcRingInjector(Arc<Mutex<VecDeque<u64>>>);

    impl CodeInjector for PcRingInjector {
        fn on_insn_start(&mut self, addr: Address, _decoded: &DecodedInst, _cpu: &CpuState) {
            if let Ok(mut g) = self.0.lock() {
                if g.len() >= 16 {
                    let _old = g.pop_front();
                }
                g.push_back(addr.offset);
            }
        }
    }
}
