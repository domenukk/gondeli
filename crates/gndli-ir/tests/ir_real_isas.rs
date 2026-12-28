//! Real 4-ISA end-to-end lowering, optimization, and verification tests against Ghidra SLEIGH
//! specs and `eval/corpus_out/`.
//!
//! Gracefully skipped when `GONDELI_SLEIGH_DIR` is unset or `eval/corpus_out/` does not exist.
//! Each architecture is compiled, tested, and dropped sequentially to keep peak RSS well under
//! the 1,024 MiB workspace cap.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gndli_ir::{OptConfig, build_mid_func, lower_function};
use gndli_lift::{Lifter, LruLiftCache, lift_function};
use gndli_loader::{LoadOptions, load_file};
use gndli_sleigh::{CompiledIsa, LanguageRegistry};

struct ArchTarget {
    tag: &'static str,
    lang_id: &'static str,
    compiler_id: Option<&'static str>,
    corpus_dir: &'static str,
}

const TARGETS: &[ArchTarget] = &[
    ArchTarget {
        tag: "x86_64",
        lang_id: "x86:LE:64:default",
        compiler_id: Some("gcc"),
        corpus_dir: "gcc",
    },
    ArchTarget {
        tag: "aarch64",
        lang_id: "AARCH64:LE:64:v8A",
        compiler_id: Some("default"),
        corpus_dir: "aarch64-linux-gnu-gcc",
    },
    ArchTarget {
        tag: "arm",
        lang_id: "ARM:LE:32:v8",
        compiler_id: Some("default"),
        corpus_dir: "arm-linux-gnueabihf-gcc",
    },
    ArchTarget {
        tag: "riscv64",
        lang_id: "RISCV:LE:64:default",
        compiler_id: Some("default"),
        corpus_dir: "riscv64-linux-gnu-gcc",
    },
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn load_isa(registry: &LanguageRegistry, target: &ArchTarget) -> Arc<CompiledIsa> {
    let isa = match registry.load_language(target.lang_id, target.compiler_id) {
        Ok(compiled) => compiled,
        Err(_err) => registry
            .load_language(target.lang_id, None)
            .expect("load language with default compiler"),
    };
    Arc::new(isa)
}

#[test]
fn real_four_isas_lower_opt_verify() {
    let Ok(sleigh_dir) = std::env::var("GONDELI_SLEIGH_DIR") else {
        return;
    };
    let sleigh_path = PathBuf::from(sleigh_dir);
    if !sleigh_path.is_dir() {
        return;
    }
    let corpus_root = repo_root().join("eval").join("corpus_out");
    if !corpus_root.is_dir() {
        return;
    }

    let mut registry = LanguageRegistry::new();
    let count = registry
        .scan_processors_dir(&sleigh_path)
        .expect("scan Ghidra Processors dir");
    assert!(count > 0);

    let sample_bins = [
        "01_control_flow.elf",
        "02_loops.elf",
        "03_switches.elf",
        "04_nested_structs.elf",
        "13_cff_obfuscated.elf",
    ];
    let opt_levels = ["O0", "O2"];
    let ir_cfg = OptConfig::default();

    let mut grand_funcs = 0usize;
    let mut grand_raw_ops = 0usize;
    let mut grand_opt_ops = 0usize;

    for target in TARGETS {
        let isa = load_isa(&registry, target);
        let cache = Arc::new(LruLiftCache::new(16_384));
        let lifter = Lifter::from_compiled_isa_arc(Arc::clone(&isa), cache);
        let mut arch_funcs = 0usize;
        let mut arch_raw = 0usize;
        let mut arch_opt = 0usize;
        let mut arch_call_args = 0usize;

        for opt in opt_levels {
            for bin_name in sample_bins {
                let elf_path = corpus_root.join(target.corpus_dir).join(opt).join(bin_name);
                if !elf_path.is_file() {
                    continue;
                }
                let (db, _report) =
                    load_file(&elf_path, &LoadOptions::default()).expect("load elf");
                let view = db.view();
                for f in view.functions() {
                    if f.is_thunk
                        || f.size.unwrap_or(0) == 0
                        || f.name.starts_with('_')
                        || !view
                            .permissions_at(f.entry)
                            .is_some_and(|p| p.contains(gndli_core::Perms::EXECUTE))
                    {
                        continue;
                    }
                    let lifted =
                        lift_function(&lifter, &view, f.entry, None).expect("lift corpus function");
                    if lifted.blocks.is_empty() {
                        continue;
                    }
                    let raw = lower_function(&lifted, &isa, &view).unwrap_or_else(|e| {
                        panic!(
                            "{} {}/{}: lower {} failed: {e}",
                            target.tag, opt, bin_name, f.name
                        )
                    });
                    raw.verify().unwrap_or_else(|e| {
                        panic!(
                            "{} {}/{}: raw verify {} failed: {e}",
                            target.tag, opt, bin_name, f.name
                        )
                    });
                    let opt_mid =
                        build_mid_func(&lifted, &isa, &view, &ir_cfg).unwrap_or_else(|e| {
                            panic!(
                                "{} {}/{}: build {} failed: {e}",
                                target.tag, opt, bin_name, f.name
                            )
                        });
                    opt_mid.verify().unwrap_or_else(|e| {
                        panic!(
                            "{} {}/{}: opt verify {} failed: {e}",
                            target.tag, opt, bin_name, f.name
                        )
                    });
                    arch_raw += raw.active_effect_count();
                    arch_opt += opt_mid.active_effect_count();
                    arch_call_args += opt_mid
                        .effects
                        .iter()
                        .filter_map(|e| match e {
                            gndli_ir::EffectOp::Call { args, .. } => Some(args.len()),
                            _ => None,
                        })
                        .sum::<usize>();
                    arch_funcs += 1;
                }
            }
        }
        assert!(
            arch_funcs > 0,
            "expected sampled functions for {}",
            target.tag
        );
        assert!(
            arch_call_args > 0,
            "expected non-empty Call::args across {} corpus functions",
            target.tag
        );
        grand_funcs += arch_funcs;
        grand_raw_ops += arch_raw;
        grand_opt_ops += arch_opt;
    }

    assert!(
        grand_funcs >= 20,
        "expected >= 20 verified corpus functions across 4 ISAs"
    );
    assert!(
        grand_opt_ops < grand_raw_ops,
        "expected net dead-op reduction across 4 ISAs (raw={grand_raw_ops}, opt={grand_opt_ops})"
    );
}

#[test]
fn sla_v4_x86_64_plt_resolves_pie_non_pie_and_copy_stubs() {
    let Ok(sla_dir) = std::env::var("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let sla_path = PathBuf::from(sla_dir);
    if !sla_path.is_dir() {
        return;
    }

    let mut registry = LanguageRegistry::new();
    let count = registry
        .scan_processors_dir(&sla_path)
        .expect("scan Ghidra .sla Processors dir");
    assert!(count > 0);
    let isa = registry
        .load_language("x86:LE:64:default", Some("gcc"))
        .expect("load x86:LE:64:default .sla v4");
    let ram = isa.info().default_space;

    // Confirm `.sla` v4 actually emits a 1-op direct `ram`-space `BranchInd` (no `Load`).
    let pie_bytes: &[u8] = &[0xff, 0x25, 0xca, 0x2f, 0x00, 0x00];
    let decoded = isa
        .decode(
            gndli_core::Address::new(ram, 0x1030),
            pie_bytes,
            isa.default_context(),
        )
        .expect("decode RIP-relative jmp");
    assert!(
        !decoded
            .ops
            .iter()
            .any(|o| o.op == gndli_sleigh::PcodeOp::Load),
        "expected .sla v4 1-op lowering without Load, got {:?}",
        decoded.ops
    );
    assert!(
        decoded.ops.iter().any(|o| {
            o.op == gndli_sleigh::PcodeOp::BranchInd
                && o.inputs
                    .first()
                    .is_some_and(|v| v.space == ram && v.offset == 0x4000)
        }),
        "expected BranchInd(ram[0x4000]), got {:?}",
        decoded.ops
    );

    let mut db =
        gndli_core::ProgramDb::new(gndli_core::ArchId::X86_64, gndli_core::Endianness::Little);
    let prov = gndli_core::Provenance::certain(gndli_core::ProvenanceKind::Loader, "test");
    {
        let mut tx = db.begin();
        // PIE `.plt.sec` stubs.
        let mut pie_plt = vec![0x90u8; 0x80];
        pie_plt[0x30..0x36].copy_from_slice(&[0xff, 0x25, 0xca, 0x2f, 0x00, 0x00]); // jmp [0x4000]
        pie_plt[0x40..0x4a]
            .copy_from_slice(&[0xf3, 0x0f, 0x1e, 0xfa, 0xff, 0x25, 0xbe, 0x2f, 0x00, 0x00]); // endbr64; jmp [0x4008]
        pie_plt[0x50..0x59]
            .copy_from_slice(&[0x48, 0x8b, 0x05, 0xb9, 0x2f, 0x00, 0x00, 0xff, 0xe0]); // mov rax, [0x4010]; jmp rax
        pie_plt[0x60..0x68].copy_from_slice(&[0x8b, 0x05, 0xb2, 0x2f, 0x00, 0x00, 0xff, 0xe0]); // mov eax, [0x4018]; jmp rax
        pie_plt[0x70..0x76].copy_from_slice(&[0xff, 0x25, 0x8a, 0x1f, 0x00, 0x00]); // jmp [0x3000] (.rodata -> 0x4020)
        tx.add_segment(
            gndli_core::Segment::initialized(
                gndli_core::AddrRange::new(ram, 0x1000, 0x1080).expect("range"),
                gndli_core::Perms::RX,
                ".plt.sec",
                Some(0),
                pie_plt,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add pie plt");
        // Non-PIE `.plt` stubs.
        let mut nopie_plt = vec![0x90u8; 0x60];
        nopie_plt[0x30..0x36].copy_from_slice(&[0xff, 0x25, 0xca, 0x2f, 0x00, 0x00]); // jmp [0x404000]
        nopie_plt[0x40..0x47].copy_from_slice(&[0xff, 0x24, 0x25, 0x08, 0x40, 0x40, 0x00]); // jmp [abs 0x404008]
        tx.add_segment(
            gndli_core::Segment::initialized(
                gndli_core::AddrRange::new(ram, 0x40_1000, 0x40_1060).expect("range"),
                gndli_core::Perms::RX,
                ".plt",
                Some(0),
                nopie_plt,
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add non-pie plt");
        // Read-only literal pool slot `0x3000 -> 0x4020`.
        tx.add_segment(
            gndli_core::Segment::initialized(
                gndli_core::AddrRange::new(ram, 0x3000, 0x3008).expect("range"),
                gndli_core::Perms::READ,
                ".rodata",
                Some(0),
                0x4020u64.to_le_bytes().to_vec(),
                prov.clone(),
            )
            .expect("seg"),
        )
        .expect("add rodata");
        // Writable `.got.plt` segments for PIE and non-PIE.
        for base in [0x4000u64, 0x40_4000u64] {
            tx.add_segment(
                gndli_core::Segment::zero_filled(
                    gndli_core::AddrRange::new(ram, base, base + 0x40).expect("range"),
                    gndli_core::Perms::RW,
                    ".got.plt",
                    prov.clone(),
                )
                .expect("seg"),
            )
            .expect("add got");
        }
        let relocs = [
            (0x4000u64, "puts"),
            (0x4008, "printf"),
            (0x4010, "memcpy"),
            (0x4018, "memset"),
            (0x4020, "strlen"),
            (0x40_4000, "malloc"),
            (0x40_4008, "free"),
        ];
        for (got_off, name) in relocs {
            let sid = tx
                .add_symbol(
                    name,
                    gndli_core::Address::new(ram, 0),
                    0,
                    gndli_core::SymbolKind::Import,
                    None,
                    prov.clone(),
                )
                .expect("add sym");
            tx.put_relocation(gndli_core::Relocation {
                addr: gndli_core::Address::new(ram, got_off),
                size: 8,
                kind: "R_X86_64_JUMP_SLOT".to_string(),
                target_symbol: Some(sid),
                target_addr: None,
                addend: 0,
                provenance: prov.clone(),
            })
            .expect("put reloc");
        }
        tx.commit().expect("commit");
    }
    let view = db.view();
    for (stub_off, want) in [
        (0x1030u64, "puts"),
        (0x1040, "printf"),
        (0x1050, "memcpy"),
        (0x1060, "memset"),
        (0x1070, "strlen"),
        (0x40_1030, "malloc"),
        (0x40_1040, "free"),
    ] {
        let got =
            gndli_ir::resolve_plt_symbol_name(&view, &isa, gndli_core::Address::new(ram, stub_off));
        assert_eq!(got.as_deref(), Some(want), "stub {stub_off:#x}");
    }

    // Real dynamic PIE ELF from varied corpus (ELF segments load as `PT_LOAD[idx]`, so scan
    // 16-byte-aligned addresses in executable segments without hardcoding stub offsets).
    let v10 = repo_root().join("eval/corpus_varied_out/gcc/O2/v10_ringbuf_crc16.elf");
    if v10.is_file() {
        let (elf_db, _) = load_file(&v10, &LoadOptions::default()).expect("load v10");
        let elf_view = elf_db.view();
        let mut resolved = Vec::new();
        for seg in elf_view.segments() {
            if seg.perms.contains(gndli_core::Perms::EXECUTE) {
                let mut off = seg.range.start;
                while off < seg.range.end {
                    let addr = gndli_core::Address::new(seg.range.space, off);
                    if let Some(name) = gndli_ir::resolve_plt_symbol_name(&elf_view, &isa, addr) {
                        resolved.push(name);
                    }
                    off = off.saturating_add(0x10);
                }
            }
        }
        assert!(
            resolved.iter().any(|n| n == "strlen")
                && resolved.iter().any(|n| n == "printf")
                && resolved.iter().any(|n| n == "memcmp"),
            "expected strlen/printf/memcmp PLT symbols in v10_ringbuf_crc16.elf under .sla v4, got {resolved:?}"
        );
    }
}
