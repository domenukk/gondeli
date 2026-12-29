//! Minimal loopback GDB TCP probe binary for live `gdb-multiarch` testing.
//!
//! Prints `PORT=<n>` once bound, serves one client via [`gndli_system::TcpGdbServer`] in
//! [`gndli_system::GdbXmlMode::GdbCompat`], and exits cleanly on detach or EOF.

#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), String> {
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    host::run().map_err(|msg| format!("gdb_tcp_probe error: {msg}"))
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    use std::env;
    use std::fs;
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use gndli_core::Address;
    use gndli_emu::PagePerm;
    use gndli_sleigh::{CompiledIsa, LanguageRegistry};
    use gndli_system::{Chip, ChipConfig, ChipId, GdbServer, GdbXmlMode, Machine, TcpGdbServer};

    pub fn run() -> Result<(), String> {
        let mut arch = None;
        let mut sleigh_dir = None;
        let mut cache_dir = None;
        let mut it = env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut next = || it.next().ok_or_else(|| format!("missing value for {arg}"));
            match arg.as_str() {
                "--arch" => arch = Some(next()?),
                "--sleigh-dir" => sleigh_dir = Some(PathBuf::from(next()?)),
                "--isa-cache-dir" => cache_dir = Some(PathBuf::from(next()?)),
                other => return Err(format!("unknown argument `{other}`")),
            }
        }
        let arch = arch.ok_or_else(|| "specify --arch (x86_64|aarch64|arm|riscv64)".to_string())?;
        let sleigh_dir = sleigh_dir
            .or_else(|| env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from))
            .ok_or_else(|| "specify --sleigh-dir or set GONDELI_SLEIGH_DIR".to_string())?;
        let (lang_id, compiler_id, code): (&str, Option<&str>, &[u8]) =
            match arch.to_ascii_lowercase().as_str() {
                // x86_64: nop; nop; hlt
                "x86_64" => ("x86:LE:64:default", Some("gcc"), &[0x90, 0x90, 0xf4, 0x90]),
                // aarch64: nop; nop; brk #0
                "aarch64" => (
                    "AARCH64:LE:64:v8A",
                    Some("default"),
                    &[
                        0x1f, 0x20, 0x03, 0xd5, 0x1f, 0x20, 0x03, 0xd5, 0x00, 0x00, 0x20, 0xd4,
                    ],
                ),
                // arm: nop (mov r0, r0); nop; bkpt #0
                "arm" => (
                    "ARM:LE:32:v8",
                    Some("default"),
                    &[
                        0x00, 0x00, 0xa0, 0xe1, 0x00, 0x00, 0xa0, 0xe1, 0x70, 0x00, 0x20, 0xe1,
                    ],
                ),
                // riscv64: addi x0, x0, 0; addi x0, x0, 0; ebreak
                "riscv64" => (
                    "RISCV:LE:64:default",
                    Some("gcc"),
                    &[
                        0x13, 0x00, 0x00, 0x00, 0x13, 0x00, 0x00, 0x00, 0x73, 0x00, 0x10, 0x00,
                    ],
                ),
                other => return Err(format!("unsupported arch `{other}`")),
            };
        let isa = load_isa(&sleigh_dir, cache_dir.as_deref(), lang_id, compiler_id)?;
        let mut machine = Machine::new();
        let mut chip = Chip::new(ChipConfig::new(ChipId(0), "cpu0"), isa)
            .map_err(|e| format!("chip init: {e}"))?;
        let base = 0x1000u64;
        chip.map_ram(base, 0x4000, PagePerm::RWX | PagePerm::INIT)
            .map_err(|e| format!("map ram: {e}"))?;
        chip.load_bytes(base, code)
            .map_err(|e| format!("load code: {e}"))?;
        let sp = chip.default_space();
        chip.emu_mut().set_pc(Address::new(sp, base));
        // Seed sample non-zero flags so `GdbCompat` packed `cpsr`/`eflags` are exercised live.
        if arch.eq_ignore_ascii_case("aarch64") {
            let _zr = chip.emu_mut().set_reg("ZR", 1);
            let _cy = chip.emu_mut().set_reg("CY", 1);
        } else if arch.eq_ignore_ascii_case("x86_64") {
            let _zf = chip.emu_mut().set_reg("ZF", 1);
            let _cf = chip.emu_mut().set_reg("CF", 1);
        }
        machine
            .add_chip(chip)
            .map_err(|e| format!("add chip: {e}"))?;

        let tcp = TcpGdbServer::bind_loopback(0)
            .map_err(|e| format!("bind tcp: {e}"))?
            .with_xml_mode(GdbXmlMode::GdbCompat);
        let port = tcp.bound_addr().port();
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "PORT={port}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        drop(stdout);

        let mut server = GdbServer::new(&mut machine);
        let _served = tcp
            .serve_one(&mut server)
            .map_err(|e| format!("serve gdb: {e}"))?;
        Ok(())
    }

    fn load_isa(
        sleigh_dir: &Path,
        cache_dir: Option<&Path>,
        lang_id: &str,
        compiler_id: Option<&str>,
    ) -> Result<Arc<CompiledIsa>, String> {
        let cf = cache_dir.map(|d| d.join(format!("{}.gndli-isa", lang_id.replace(':', "_"))));
        if let Some(ref p) = cf
            && p.is_file()
            && let Ok(bytes) = fs::read(p)
            && let Ok(isa) = CompiledIsa::from_bytes(&bytes)
        {
            return Ok(Arc::new(isa));
        }
        let mut reg = LanguageRegistry::new();
        reg.scan_processors_dir(sleigh_dir)
            .map_err(|e| format!("scan sleigh: {e}"))?;
        let isa = reg
            .load_language(lang_id, compiler_id)
            .map_err(|e| format!("load `{lang_id}`: {e}"))?;
        if let Some(ref p) = cf {
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let blob = isa.to_bytes().map_err(|e| e.to_string())?;
            fs::write(p, blob).map_err(|e| e.to_string())?;
        }
        Ok(Arc::new(isa))
    }
}
