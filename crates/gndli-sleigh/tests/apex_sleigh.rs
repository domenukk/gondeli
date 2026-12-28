//! Offline and external differential tests for `CtorSemanticHash`, `CompileConfig` defaults,
//! `RootLut16Table` (including per-subtree byte-offset selection), and `exec_only` `.sla` v4.

use std::env;
use std::path::{Path, PathBuf};

use gndli_core::{Address, DEFAULT_RAM_SPACE};
use gndli_sleigh::{
    CompileConfig, CompiledIsa, ContextState, CtorSemanticHash, diff_ctor_semantic_hashes,
};

fn collect_sla_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().and_then(|e| e.to_str()) == Some("sla") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn ctor_semantic_hash_ignores_display_only_slaspec_edits() {
    let base = "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc r0 r1 ];
define token op(8) opc=(0,7);
:nop is opc=0x00 { }
:inc is opc=0x01 { r0 = r0 + 1; }
:clr is opc=0x02 { r1 = 0; }
";
    let display_tweaked = "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc r0 r1 ];
define token op(8) opc=(0,7);
:NOP_ALIAS is opc=0x00 { }
:INC_R0    is opc=0x01 { r0 = r0 + 1; }
:CLEAR_R1  is opc=0x02 { r1 = 0; }
";
    let semantic_tweaked = "\
define endian=little;
define alignment=1;
define space ram type=ram_space size=4 default;
define space register type=register_space size=4;
define register offset=0 size=4 [ pc r0 r1 ];
define token op(8) opc=(0,7);
:nop is opc=0x00 { }
:inc is opc=0x01 { r0 = r0 + 2; }
:clr is opc=0x02 { r1 = 0; }
";
    let a = CompiledIsa::from_slaspec_str("a.slaspec", base, CompileConfig::default()).expect("a");
    let b = CompiledIsa::from_slaspec_str("b.slaspec", display_tweaked, CompileConfig::default())
        .expect("b");
    let c = CompiledIsa::from_slaspec_str("c.slaspec", semantic_tweaked, CompileConfig::default())
        .expect("c");

    let ha = a.ctor_semantic_hashes();
    let hb = b.ctor_semantic_hashes();
    let hc = c.ctor_semantic_hashes();
    assert!(!ha.is_empty());
    assert_eq!(
        ha, hb,
        "display-only edits must not alter constructor hashes"
    );
    assert_eq!(a.spec_semantic_digest(), b.spec_semantic_digest());
    assert!(diff_ctor_semantic_hashes(&ha, &hb).is_semantically_identical());

    let diff = diff_ctor_semantic_hashes(&ha, &hc);
    assert!(!diff.is_semantically_identical());
    assert_eq!(diff.changed.len(), 1);
    assert_ne!(a.spec_semantic_digest(), c.spec_semantic_digest());

    let op_hash = CtorSemanticHash::from_pcode_ops(&[]);
    assert_eq!(op_hash.to_hex().len(), 64);
}

#[test]
fn compile_config_serde_defaults_exec_only_and_hot_isa() {
    let cfg: CompileConfig = serde_json::from_str("{}").expect("empty config");
    assert!(cfg.prefer_sla);
    assert!(!cfg.exec_only);
    assert!(!cfg.enable_hot_isa);

    let fast = CompileConfig::fast_exec();
    assert!(fast.prefer_sla);
    assert!(fast.exec_only);
    assert!(fast.enable_hot_isa);

    let hot = CompileConfig::default().with_hot_isa(true);
    assert!(hot.enable_hot_isa);
    assert!(!hot.exec_only);
}

#[test]
fn root_lut16_and_exec_only_all_137_sla_specs() {
    let Some(dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let files = collect_sla_files(Path::new(&dir));
    assert!(!files.is_empty());

    let mut seed = 0xfeed_face_cafe_beefu64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for path in &files {
        let bytes = std::fs::read(path).expect("read sla");
        let full = CompiledIsa::from_sla_bytes(&bytes, CompileConfig::default())
            .unwrap_or_else(|e| panic!("full load {}: {e}", path.display()));
        let exec = CompiledIsa::from_sla_bytes(
            &bytes,
            CompileConfig {
                exec_only: true,
                enable_hot_isa: false,
                ..CompileConfig::default()
            },
        )
        .unwrap_or_else(|e| panic!("exec_only load {}: {e}", path.display()));
        assert!(!full.is_exec_only());
        assert!(exec.is_exec_only());
        assert_ne!(full.spec_digest(), exec.spec_digest());
        let stats = full
            .root_lut_stats()
            .unwrap_or_else(|| panic!("{}: expected RootLut16Table", path.display()));
        let offsets = full.root_lut_offsets();
        assert_eq!(offsets.len(), stats.0);
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            match name {
                "AARCH64.sla" => {
                    println!("[root_lut] AARCH64 stats={stats:?} offsets={offsets:?}");
                    assert!(
                        offsets.iter().any(|o| o.b0_off >= 2),
                        "AArch64 LE RootLut16Table must index high bytes, got {offsets:?}"
                    );
                    assert!(
                        stats.1 > 0,
                        "AArch64 RootLut16Table must allocate stage-2 pages"
                    );
                }
                "ARM8_le.sla" => {
                    println!("[root_lut] ARM8_le stats={stats:?} offsets={offsets:?}");
                    assert!(
                        offsets.iter().any(|o| o.b0_off >= 2),
                        "ARM32 LE RootLut16Table must index high bytes for ARM mode, got {offsets:?}"
                    );
                    assert!(
                        offsets.iter().any(|o| o.b0_off <= 1),
                        "ARM8_le RootLut16Table must index low bytes for Thumb mode, got {offsets:?}"
                    );
                }
                "x86-64.sla" => {
                    println!("[root_lut] x86-64 stats={stats:?} offsets={offsets:?}");
                }
                _ => {}
            }
        }
        let t1 = full.sla_tables().expect("sla tables");
        let t2 = full.clone().sla_tables().expect("cloned sla tables");
        assert!(std::sync::Arc::ptr_eq(&t1, &t2), "O(1) Arc sharing");
        assert_eq!(
            full.spec_semantic_digest(),
            exec.spec_semantic_digest(),
            "{}: exec_only changed spec_semantic_digest",
            path.display()
        );

        let def_ctx = full.default_context();
        let alt_ctx = ContextState::from_words([
            next_u64() as u32,
            next_u64() as u32,
            next_u64() as u32,
            next_u64() as u32,
        ]);
        // Probe truncated (0..=4 bytes) and 8-byte inputs under default and random contexts.
        assert_eq!(full.verify_root_lut_at(&[], def_ctx), Some(true));
        for b0 in (0..=255u8).step_by(5) {
            let mut buf = [0u8; 8];
            buf[0] = b0;
            buf[1..8].copy_from_slice(&next_u64().to_le_bytes()[..7]);
            for trunc in [1usize, 2, 3, 4] {
                assert_eq!(
                    full.verify_root_lut_at(&buf[..trunc], def_ctx),
                    Some(true),
                    "{}: {trunc}-byte LUT mismatch on {:02x?}",
                    path.display(),
                    &buf[..trunc]
                );
            }
            for ctx in [def_ctx, alt_ctx] {
                assert_eq!(
                    full.verify_root_lut_at(&buf, ctx),
                    Some(true),
                    "{}: 8-byte LUT mismatch on {buf:02x?}",
                    path.display()
                );
            }
            let addr = Address::new(DEFAULT_RAM_SPACE, 0x1000);
            match (
                full.decode(addr, &buf, def_ctx),
                exec.decode(addr, &buf, def_ctx),
            ) {
                (Ok(df), Ok(de)) => {
                    assert_eq!(df.len, de.len, "{}", path.display());
                    assert_eq!(
                        df.delay_slot_bytes,
                        de.delay_slot_bytes,
                        "{}",
                        path.display()
                    );
                    assert_eq!(df.ops, de.ops, "{}", path.display());
                    assert_eq!(df.next_context, de.next_context, "{}", path.display());
                    assert_eq!(df.context_commits, de.context_commits, "{}", path.display());
                    assert!(de.mnemonic.is_empty());
                    assert!(de.operands_text.is_empty());
                }
                (Err(_), Err(_)) => {}
                (a, b) => panic!("{}: full={a:?} exec={b:?}", path.display()),
            }
        }
    }
    println!(
        "[apex_sleigh] verified RootLut16Table + exec_only parity on {} .sla specs",
        files.len()
    );
}
