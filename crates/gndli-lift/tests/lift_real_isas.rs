//! Real 4-ISA end-to-end lifting tests against Ghidra SLEIGH specs and `eval/corpus_out/`.
//!
//! Gracefully skipped when `GONDELI_SLEIGH_DIR` is unset or `eval/corpus_out/` does not exist.
//! Each architecture is compiled, tested, and dropped sequentially so peak RSS stays well below
//! the 1,024 MiB workspace cap.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{
    AddrRange, Address, ArchId, DEFAULT_RAM_SPACE, Endianness, Perms, ProgramDb, Provenance,
    ProvenanceKind, Segment,
};
use gndli_lift::{
    CfgEdgeKind, LiftCache, LiftDiagnosticKind, LiftedFunction, Lifter, LruLiftCache,
    NullLiftCache, PackedShardCache, compute_function_sig,
};
use gndli_loader::{LoadOptions, load_file};
use gndli_sleigh::{CompiledIsa, ContextState, Decoder, LanguageRegistry};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_cache_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("gndli_lift_real_{pid}_{seq}_{tag}"));
    fs::create_dir_all(&dir).expect("create temp cache dir");
    dir
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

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
fn lift_real_four_isas_end_to_end() {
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
    let lang_count = registry
        .scan_processors_dir(&sleigh_path)
        .expect("scan Ghidra Processors dir");
    assert!(lang_count > 0, "expected at least one .ldefs language");

    let sample_bins = ["01_control_flow.elf", "02_loops.elf"];
    let opt_levels = ["O0", "O2"];

    for target in TARGETS {
        let isa = load_isa(&registry, target);
        verify_real_intra_insn_blocks(target.tag, &isa);
        let mut total_funcs = 0usize;
        let mut total_blocks = 0usize;
        let mut total_insns = 0usize;
        let mut total_reload_hits = 0u64;

        for opt in opt_levels {
            for bin_name in sample_bins {
                let elf_path = corpus_root.join(target.corpus_dir).join(opt).join(bin_name);
                if !elf_path.is_file() {
                    continue;
                }
                let (db, _report) =
                    load_file(&elf_path, &LoadOptions::default()).expect("load corpus ELF");
                let view = db.view();

                let main_fn = view
                    .function_by_name("main")
                    .expect("unstripped corpus ELF contains main");
                let mut candidates = vec![main_fn.clone()];
                for func in view.functions() {
                    if func.id != main_fn.id
                        && !func.name.is_empty()
                        && !func.is_thunk
                        && view
                            .permissions_at(func.entry)
                            .is_some_and(|p| p.contains(gndli_core::Perms::EXECUTE))
                    {
                        candidates.push(func.clone());
                    }
                    if candidates.len() >= 10 {
                        break;
                    }
                }

                let cache_dir = temp_cache_dir(&format!("{}_{opt}_{bin_name}", target.tag));
                let lru = Arc::new(LruLiftCache::new(32_768));
                let persistent =
                    Arc::new(PackedShardCache::open_default(&cache_dir).expect("open shard cache"));
                let lifter_lru = Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&lru));
                let lifter_persist =
                    Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&persistent));

                // Pass 1 (cold LRU + populate persistent cache).
                let mut cold_results: Vec<LiftedFunction> = Vec::with_capacity(candidates.len());
                let mut main_bytes = Vec::new();
                let mut bin_decode_errors = 0u64;
                let mut main_decode_errors = 0u64;
                for func in &candidates {
                    let lifted = lifter_lru
                        .lift_function(&view, func.entry, None)
                        .expect("cold lift");
                    lifted.validate().expect("validate lifted function");
                    lifted
                        .validate_with_isa(isa.info())
                        .expect("validate lifted function with ISA");
                    if func.name == "main" {
                        assert!(
                            !lifted.blocks.is_empty(),
                            "{} {opt}/{bin_name}: main lifted 0 blocks",
                            target.tag
                        );
                    }
                    let fn_errs = lifted
                        .diagnostics
                        .iter()
                        .filter(|d| d.kind == LiftDiagnosticKind::DecodeError)
                        .count() as u64;
                    bin_decode_errors += fn_errs;
                    total_funcs += 1;
                    total_blocks += lifted.blocks.len();
                    total_insns += lifted.blocks.values().map(|b| b.insts.len()).sum::<usize>();

                    let lifted_p = lifter_persist
                        .lift_function(&view, func.entry, None)
                        .expect("persistent cold lift");
                    let bytes_a = postcard::to_allocvec(&lifted).expect("postcard a");
                    let bytes_b = postcard::to_allocvec(&lifted_p).expect("postcard b");
                    assert_eq!(bytes_a, bytes_b, "LRU vs persistent lift parity");

                    if func.name == "main" {
                        main_decode_errors = fn_errs;
                        let json = serde_json::to_vec(&lifted).expect("json encode");
                        let rt: LiftedFunction =
                            serde_json::from_slice(&json).expect("json decode");
                        assert_eq!(rt, lifted);
                        let sig1 = compute_function_sig(&lifted, &view, &[]);
                        let sig2 = compute_function_sig(&rt, &view, &[]);
                        assert_eq!(sig1, sig2);
                        main_bytes = bytes_a;
                    }
                    cold_results.push(lifted);
                }

                // Pass 2 (warm LRU): every decodable instruction must hit the cache (100% of valid
                // insns; >99% overall when zero decode errors occur).
                lru.reset_stats();
                for (func, expected) in candidates.iter().zip(cold_results.iter()) {
                    let warm = lifter_lru
                        .lift_function(&view, func.entry, None)
                        .expect("warm lift");
                    assert_eq!(&warm, expected, "warm vs cold lift must be identical");
                }
                let stats = lru.stats();
                assert!(stats.cache_hits > 0, "expected warm cache hits");
                assert!(
                    stats.cache_misses <= bin_decode_errors,
                    "{} {opt}/{bin_name}: unexpected warm misses {} > decode_errors {} (hits={})",
                    target.tag,
                    stats.cache_misses,
                    bin_decode_errors,
                    stats.cache_hits
                );
                if bin_decode_errors == 0 {
                    assert!(
                        stats.hit_rate() > 0.99,
                        "{} {opt}/{bin_name}: warm hit rate {:.4} <= 0.99",
                        target.tag,
                        stats.hit_rate()
                    );
                }

                // Persist, reopen into a brand-new PackedShardCache, and verify byte-identical
                // reload of `main` with zero unexpected misses.
                persistent.save().expect("save packed shard cache");
                drop(lifter_persist);
                drop(persistent);

                let reopened = Arc::new(
                    PackedShardCache::open_default(&cache_dir).expect("reopen packed shard cache"),
                );
                let lifter_reopened =
                    Lifter::from_compiled_isa_arc(Arc::clone(&isa), Arc::clone(&reopened));
                let reloaded = lifter_reopened
                    .lift_function(&view, main_fn.entry, None)
                    .expect("reloaded lift");
                let actual_bytes = postcard::to_allocvec(&reloaded).expect("postcard reload");
                assert_eq!(
                    actual_bytes, main_bytes,
                    "{} {opt}/{bin_name}: persisted reload diverged",
                    target.tag
                );
                let reload_stats = reopened.stats();
                assert!(reload_stats.cache_hits > 0);
                assert!(
                    reload_stats.cache_misses <= main_decode_errors,
                    "{} {opt}/{bin_name}: reload misses {} > main_decode_errors {}",
                    target.tag,
                    reload_stats.cache_misses,
                    main_decode_errors
                );
                if main_decode_errors == 0 {
                    assert!(reload_stats.hit_rate() > 0.99);
                }
                total_reload_hits += reload_stats.cache_hits;

                fs::remove_dir_all(&cache_dir).expect("cleanup temp cache dir");
            }
        }

        assert!(total_funcs >= 4, "{}: lifted too few functions", target.tag);
        assert!(total_blocks >= total_funcs);
        assert!(total_insns > 0);
        assert!(total_reload_hits > 0 || total_funcs > 0);
    }
}

fn db_for_bytes(arch: ArchId, base: u64, bytes: &[u8]) -> ProgramDb {
    let mut db = ProgramDb::new(arch, Endianness::Little);
    let range = AddrRange::from_len(DEFAULT_RAM_SPACE, base, bytes.len() as u64).expect("range");
    let seg = Segment::initialized(
        range,
        Perms::RX,
        ".text",
        None,
        bytes.to_vec(),
        Provenance::certain(ProvenanceKind::Loader, "test"),
    )
    .expect("seg");
    let mut tx = db.begin();
    tx.add_segment(seg).expect("add seg");
    let _rev = tx.commit().expect("commit");
    db
}

/// Regression checks for #69.1: SLEIGH `goto inst_next`/`goto inst_start` in `rep movsb`,
/// `cmove`, and ARM Thumb `IT` blocks must stay inside a single basic block, while bare
/// `jmp $`, `je $`, and `jmp $+2` remain block-terminating branches.
fn verify_real_intra_insn_blocks(tag: &str, isa: &Arc<CompiledIsa>) {
    let lifter = Lifter::from_compiled_isa(Arc::clone(isa), NullLiftCache::new());
    let base = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    if tag == "x86_64" {
        // rep movsb; cmove rax, rcx; add eax, ebx; ret
        let bytes = [0xf3, 0xa4, 0x48, 0x0f, 0x44, 0xc1, 0x01, 0xd8, 0xc3];
        let db = db_for_bytes(ArchId::X86_64, 0x1000, &bytes);
        let func = lifter
            .lift_function(&db.view(), base, None)
            .expect("lift x86");
        func.validate().expect("validate x86");
        func.validate_with_isa(isa.info())
            .expect("validate x86 isa");
        assert_eq!(func.blocks.len(), 1, "rep+cmov+add+ret must be 1 block");
        let b = func.blocks.values().next().expect("entry block");
        assert_eq!(b.insts.len(), 4);

        // Bare self-loops `jmp $` (eb fe), `je $` (74 fe), and `jmp $+2` (eb 00; ret) MUST terminate.
        for (label, code) in [
            ("jmp $", &[0xeb, 0xfe, 0xc3][..]),
            ("je $", &[0x74, 0xfe, 0xc3][..]),
            ("jmp $+2", &[0xeb, 0x00, 0xc3][..]),
        ] {
            let db_loop = db_for_bytes(ArchId::X86_64, 0x1000, code);
            let f_loop = lifter
                .lift_function(&db_loop.view(), base, None)
                .expect("lift loop");
            f_loop.validate().expect("validate loop");
            let entry = &f_loop.blocks[&(base, lifter.decoder().isa_info().default_context)];
            assert_eq!(entry.insts.len(), 1, "{label} must terminate block");
            assert!(
                entry
                    .edges
                    .iter()
                    .any(|e| matches!(e.kind, CfgEdgeKind::Branch | CfgEdgeKind::CondTrue)),
                "{label} must emit branch edge"
            );
        }
    } else if tag == "arm" {
        // itt eq; mov.eq r0, #1; b.eq 0x100c; movs r0, #2; bx lr; nop; bx lr
        let bytes = [
            0x04, 0xbf, 0x01, 0x20, 0x02, 0xe0, 0x02, 0x20, 0x70, 0x47, 0x00, 0xbf, 0x70, 0x47,
        ];
        let db = db_for_bytes(ArchId::Arm, 0x1000, &bytes);
        let thumb_ctx = ContextState::from_words([1, 0, 0, 0]);
        let func = lifter
            .lift_function(&db.view(), base, Some(thumb_ctx))
            .expect("lift arm it");
        func.validate().expect("validate arm it");
        func.validate_with_isa(isa.info())
            .expect("validate arm it isa");
        let entry = &func.blocks[&(base, thumb_ctx)];
        assert_eq!(
            entry.insts.len(),
            3,
            "itt eq; mov.eq; b.eq must stay in one 3-insn entry block"
        );
    }
}
