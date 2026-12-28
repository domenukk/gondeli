//! Offline and external Ghidra 12.2 tests for the clean-room `.sla` v4 backend.

use std::collections::BTreeSet;
use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gndli_core::{Address, ArchId, DEFAULT_RAM_SPACE, Endianness};
use gndli_sleigh::sla_v4::{MAX_SLA_UNCOMPRESSED, SLA_V4_MAGIC};
use gndli_sleigh::{CompileConfig, CompiledIsa, LanguageRegistry, SleighError};

#[test]
fn sla_v4_offline_rejects_bad_magic_truncation_and_bomb() {
    let cfg = CompileConfig::default();

    // Empty & invalid magic.
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&[], cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));
    assert!(matches!(
        CompiledIsa::from_sla_bytes(b"sla\x03", cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));
    assert!(matches!(
        CompiledIsa::from_sla_bytes(b"NOPE1234", cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // Truncated zlib stream.
    let mut trunc = SLA_V4_MAGIC.to_vec();
    trunc.extend_from_slice(&[0x78, 0x9c, 0x03]);
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&trunc, cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // Empty valid zlib payload (0 bytes inflated).
    let mut enc_empty = ZlibEncoder::new(SLA_V4_MAGIC.to_vec(), Compression::fast());
    enc_empty.write_all(&[]).expect("write empty");
    let empty_blob = enc_empty.finish().expect("finish empty");
    assert!(matches!(
        CompiledIsa::from_sla_bytes(&empty_blob, cfg.clone()),
        Err(SleighError::SlaFormat(_))
    ));

    // 65 MiB all-zero zlib bomb (compresses to ~65 KiB, must be rejected cleanly).
    let mut enc_bomb = ZlibEncoder::new(SLA_V4_MAGIC.to_vec(), Compression::fast());
    let chunk = vec![0u8; 1024 * 1024];
    let target_mib = (MAX_SLA_UNCOMPRESSED / (1024 * 1024)) + 1;
    for _ in 0..target_mib {
        enc_bomb.write_all(&chunk).expect("write bomb chunk");
    }
    let bomb = enc_bomb.finish().expect("finish bomb");
    let err = CompiledIsa::from_sla_bytes(&bomb, cfg.clone())
        .expect_err("65 MiB zlib bomb must be rejected");
    assert!(
        matches!(err, SleighError::SlaFormat(ref msg) if msg.contains("exceeds limit")),
        "unexpected bomb error: {err:?}"
    );

    // Deterministic malformed packed payloads (0 panics).
    let mut seed = 0x1357_9bdf_2468_ace0u64;
    for _ in 0..100 {
        let mut raw = Vec::new();
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let len = (seed as usize) % 64;
        for _ in 0..len {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            raw.push((seed & 0xff) as u8);
        }
        let mut enc = ZlibEncoder::new(SLA_V4_MAGIC.to_vec(), Compression::fast());
        enc.write_all(&raw).expect("write fuzz");
        let blob = enc.finish().expect("finish fuzz");
        let _res = CompiledIsa::from_sla_bytes(&blob, cfg.clone());
    }
}

fn collect_sla_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(|e| e.to_str()) == Some("sla") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn sla_v4_load_all_ghidra_specs_and_cache_roundtrip() {
    let Some(dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let root = PathBuf::from(dir);
    assert!(root.is_dir(), "GONDELI_GHIDRA_SLA_DIR is not a directory");

    let files = collect_sla_files(&root);
    assert!(!files.is_empty(), "no .sla files found under {root:?}");

    let mut families = BTreeSet::new();
    let mut loaded = 0usize;
    for path in &files {
        if let Ok(rel) = path.strip_prefix(&root)
            && let Some(first) = rel.components().next()
        {
            families.insert(first.as_os_str().to_string_lossy().into_owned());
        }
        let t0 = Instant::now();
        let isa = CompiledIsa::from_sla_path(path, CompileConfig::default())
            .unwrap_or_else(|err| panic!("failed to load {}: {err}", path.display()));
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let info = isa.info();
        assert!(!info.spaces.is_empty(), "{}", path.display());
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && matches!(name, "x86-64.sla" | "AARCH64.sla" | "hexagon.sla")
        {
            println!(
                "[sla_v4] loaded {name} in {elapsed_ms:.2} ms (regs={}, userops={})",
                info.registers.len(),
                info.user_ops.len()
            );
        }
        loaded += 1;
    }
    println!(
        "[sla_v4] loaded {loaded}/{} .sla files across {} families",
        files.len(),
        families.len()
    );
    assert_eq!(loaded, files.len());
    if files.len() == 137 {
        assert_eq!(families.len(), 38);
    }

    // Verify LanguageRegistry prefers `.sla` when present and `.gisa` cache roundtrips.
    let mut reg = LanguageRegistry::new();
    let count = reg.scan_processors_dir(&root).expect("scan sla dir");
    assert!(count > 0);
    let isa = reg
        .load_language("x86:LE:64:default", Some("gcc"))
        .expect("load x86:LE:64:default via .sla");
    let blob = isa.to_bytes().expect("serialize .sla-backed CompiledIsa");
    let restored = CompiledIsa::from_bytes(&blob).expect("restore .sla-backed CompiledIsa");
    assert_eq!(isa.spec_digest(), restored.spec_digest());
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    let d1 = isa
        .decode(addr, &[0x48, 0x89, 0xd8], isa.default_context())
        .expect("decode mov");
    let d2 = restored
        .decode(addr, &[0x48, 0x89, 0xd8], restored.default_context())
        .expect("decode mov restored");
    assert_eq!(d1, d2);
}

/// Minimal ELF32/ELF64 executable-segment slice extractor for differential corpus testing.
fn extract_elf_exec_slices(bytes: &[u8]) -> Vec<(u64, &[u8])> {
    if bytes.len() < 64 || !bytes.starts_with(b"\x7fELF") {
        return Vec::new();
    }
    let is_64 = bytes[4] == 2;
    let is_le = bytes[5] == 1;
    let r16 = |o: usize| {
        if is_le {
            u16::from_le_bytes([bytes[o], bytes[o + 1]])
        } else {
            u16::from_be_bytes([bytes[o], bytes[o + 1]])
        }
    };
    let r32 = |o: usize| {
        if is_le {
            u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        } else {
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        }
    };
    let r64 = |o: usize| {
        if is_le {
            u64::from_le_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        } else {
            u64::from_be_bytes([
                bytes[o],
                bytes[o + 1],
                bytes[o + 2],
                bytes[o + 3],
                bytes[o + 4],
                bytes[o + 5],
                bytes[o + 6],
                bytes[o + 7],
            ])
        }
    };
    let (shoff, shent, shnum, shstrndx) = if is_64 {
        (
            r64(40) as usize,
            usize::from(r16(58)),
            usize::from(r16(60)),
            usize::from(r16(62)),
        )
    } else {
        (
            r32(32) as usize,
            usize::from(r16(46)),
            usize::from(r16(48)),
            usize::from(r16(50)),
        )
    };
    let mut out = Vec::new();
    if shoff == 0 || shent < if is_64 { 64 } else { 40 } || shstrndx >= shnum {
        return out;
    }
    let shstr_hdr = shoff + shstrndx * shent;
    if shstr_hdr + shent > bytes.len() {
        return out;
    }
    let (str_off, str_sz) = if is_64 {
        (r64(shstr_hdr + 24) as usize, r64(shstr_hdr + 32) as usize)
    } else {
        (r32(shstr_hdr + 16) as usize, r32(shstr_hdr + 20) as usize)
    };
    if str_off + str_sz > bytes.len() {
        return out;
    }
    let shstr = &bytes[str_off..str_off + str_sz];
    for i in 0..shnum {
        let b = shoff + i * shent;
        if b + shent > bytes.len() {
            break;
        }
        let name_off = r32(b) as usize;
        if name_off >= shstr.len() {
            continue;
        }
        let name_end = shstr[name_off..]
            .iter()
            .position(|&c| c == 0)
            .map_or(shstr.len(), |p| name_off + p);
        if &shstr[name_off..name_end] != b".text" {
            continue;
        }
        let (va, off, sz) = if is_64 {
            (r64(b + 16), r64(b + 24) as usize, r64(b + 32) as usize)
        } else {
            (
                u64::from(r32(b + 12)),
                r32(b + 16) as usize,
                r32(b + 20) as usize,
            )
        };
        if off + sz <= bytes.len() && sz > 0 {
            out.push((va, &bytes[off..off + sz]));
        }
    }
    out
}

#[test]
fn sla_v4_diff_against_wazabin_four_isas() {
    let (Some(sla_dir), Some(spec_dir)) = (
        env::var_os("GONDELI_GHIDRA_SLA_DIR"),
        env::var_os("GONDELI_SLEIGH_DIR"),
    ) else {
        return;
    };
    let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../eval/corpus_out");
    if !corpus.join("manifest.json").is_file() {
        return;
    }

    let mut sla_reg = LanguageRegistry::new();
    sla_reg
        .scan_processors_dir(Path::new(&sla_dir))
        .expect("scan sla_dir");
    let mut waz_reg = LanguageRegistry::new();
    waz_reg
        .scan_processors_dir(Path::new(&spec_dir))
        .expect("scan spec_dir");

    let targets = [
        (
            "x86:LE:64:default",
            Some("gcc"),
            "gcc",
            ArchId::X86_64,
            Endianness::Little,
            1usize,
            false,
        ),
        (
            "AARCH64:LE:64:v8A",
            None,
            "aarch64-linux-gnu-gcc",
            ArchId::Aarch64,
            Endianness::Little,
            4,
            false,
        ),
        (
            "ARM:LE:32:v8",
            None,
            "arm-linux-gnueabihf-gcc",
            ArchId::Arm,
            Endianness::Little,
            2,
            true,
        ),
        (
            "RISCV:LE:64:default",
            Some("gcc"),
            "riscv64-linux-gnu-gcc",
            ArchId::Riscv64,
            Endianness::Little,
            2,
            false,
        ),
    ];

    for (lang_id, cc, compiler, _arch, _endian, stride, thumb_mode) in targets {
        let sla_isa = sla_reg
            .load_language_with_config(lang_id, cc, true)
            .unwrap_or_else(|e| panic!("sla load {lang_id}: {e}"));
        let waz_isa = waz_reg
            .load_language_with_config(lang_id, cc, false)
            .unwrap_or_else(|e| panic!("waz load {lang_id}: {e}"));

        let mut sla_ctx = sla_isa.default_context();
        let mut waz_ctx = waz_isa.default_context();
        if thumb_mode {
            let _s = sla_isa.info().set_context_field(&mut sla_ctx, "TMode", 1);
            let _w = waz_isa.info().set_context_field(&mut waz_ctx, "TMode", 1);
        }

        let mut bins: Vec<PathBuf> = Vec::new();
        for opt in ["O2", "O0"] {
            let dir = corpus.join(compiler).join(opt);
            if let Ok(entries) = std::fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with(".elf") && !n.ends_with(".stripped.elf"))
                    {
                        bins.push(p);
                    }
                }
            }
        }
        bins.sort();

        let mut compared = 0usize;
        let mut mismatches = Vec::new();
        'outer: for bin in bins {
            let data = std::fs::read(&bin).expect("read elf");
            for (va, slice) in extract_elf_exec_slices(&data) {
                let mut pos = 0usize;
                while pos < slice.len() && compared < 1_500 {
                    let addr = Address::new(DEFAULT_RAM_SPACE, va + pos as u64);
                    let window = &slice[pos..slice.len().min(pos + 16)];
                    let rw = waz_isa.decode(addr, window, waz_ctx);
                    let rs = sla_isa.decode(addr, window, sla_ctx);
                    match (rw, rs) {
                        (Ok(dw), Ok(ds)) => {
                            let len_ok = dw.len == ds.len;
                            let mnem_ok = dw.mnemonic == ds.mnemonic;
                            let ctx_ok = dw.next_context == ds.next_context;
                            let commits_ok = dw.context_commits == ds.context_commits;
                            if !(len_ok && mnem_ok && ctx_ok && commits_ok) && mismatches.len() < 10
                            {
                                mismatches.push(format!(
                                        "{lang_id} @ {addr} {:02x?}: waz=(len={}, mnem='{}', ctx={:?}, cm={:?}) vs sla=(len={}, mnem='{}', ctx={:?}, cm={:?})",
                                        &window[..window.len().min(dw.len.max(ds.len) as usize)],
                                        dw.len, dw.mnemonic, dw.next_context, dw.context_commits,
                                        ds.len, ds.mnemonic, ds.next_context, ds.context_commits,
                                    ));
                            }
                            compared += 1;
                            pos += usize::from(dw.len.max(1));
                            if compared >= 1_500 {
                                break 'outer;
                            }
                        }
                        (Ok(dw), Err(es)) => {
                            if mismatches.len() < 10 {
                                mismatches.push(format!(
                                    "{lang_id} @ {addr} {:02x?}: waz OK ('{}' len={}) but sla ERR: {es}",
                                    &window[..window.len().min(dw.len as usize)],
                                    dw.mnemonic, dw.len
                                ));
                            }
                            pos += usize::from(dw.len.max(1));
                        }
                        (Err(_ew), Err(_es)) => {
                            pos += stride;
                        }
                        (Err(_ew), Ok(ds)) => {
                            pos += usize::from(ds.len.max(1));
                        }
                    }
                }
            }
        }
        println!(
            "[sla_v4 diff] {lang_id}: compared={compared}, mismatches={}",
            mismatches.len()
        );
        assert!(
            compared >= 1_000,
            "{lang_id}: expected >= 1,000 compared instructions, got {compared}"
        );
        assert!(
            mismatches.is_empty(),
            "{lang_id}: found {} mismatch(es):\n  {}",
            mismatches.len(),
            mismatches.join("\n  ")
        );
    }
}
