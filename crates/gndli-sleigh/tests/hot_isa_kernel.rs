//! Kernel-scale `hot_isa` coverage, speedup, and strict differential parity tests (`P2-13`),
//! plus `x86_64` 64-bit long-mode legacy opcode & `0x67` `MOVSXD` regression tests (`P2-14`).

#[path = "common/elf.rs"]
mod elf;
#[path = "common/pcode_eval.rs"]
mod pcode_eval;

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gndli_core::{Address, DEFAULT_RAM_SPACE};
use gndli_sleigh::{CompiledIsa, ContextState, DecodedInst, IsaInfo, LanguageRegistry};

use elf::{ElfSlice, extract_elf_text};
use pcode_eval::{ParityCheckOpts, assert_hot_matches_ref, eval_pcode_semantic};

fn check_parity(
    label: &str,
    info: &IsaInfo,
    addr: Address,
    raw: &[u8],
    hot: &DecodedInst,
    reference: &DecodedInst,
    is_rv: bool,
) -> Result<(), String> {
    if hot.len != reference.len {
        return Err(format!(
            "{label} @ {addr} {raw:02x?}: len {}!={}",
            hot.len, reference.len
        ));
    }
    if hot.next_context != reference.next_context
        || hot.context_commits != reference.context_commits
    {
        return Err(format!(
            "{label} @ {addr} {raw:02x?}: ctx {:?}/{:?} != {:?}/{:?}",
            hot.next_context,
            hot.context_commits,
            reference.next_context,
            reference.context_commits
        ));
    }
    if hot.mnemonic != reference.mnemonic || hot.operands_text != reference.operands_text {
        return Err(format!(
            "{label} @ {addr} {raw:02x?}: disp `{} {}` != `{} {}`",
            hot.mnemonic, hot.operands_text, reference.mnemonic, reference.operands_text
        ));
    }
    for seed in [0u64, 0x1234_5678_9abc_def0, 0xffff_ffff_ffff_ffff] {
        let eh = eval_pcode_semantic(info, hot, seed, is_rv);
        let er = eval_pcode_semantic(info, reference, seed, is_rv);
        if eh != er {
            return Err(format!(
                "{label} @ {addr} {raw:02x?} `{} {}`: sem hot_regs={:?} ref_regs={:?} hot_eff={:?} ref_eff={:?}",
                reference.mnemonic,
                reference.operands_text,
                eh.regs,
                er.regs,
                eh.effects,
                er.effects
            ));
        }
    }
    Ok(())
}

struct MeasureOpts {
    stride: usize,
    is_rv: bool,
    parity_cap: usize,
}

struct MeasureResult {
    hits: usize,
    total: usize,
}

fn measure_slices(
    label: &str,
    ref_isa: &CompiledIsa,
    hot_isa: &CompiledIsa,
    ctx: ContextState,
    slices: &[ElfSlice],
    opts: MeasureOpts,
) -> MeasureResult {
    let dump = env::var_os("GNDLI_HOT_DUMP").is_some();
    let parity_cap = if env::var_os("GNDLI_HOT_PARITY_ALL").is_some() {
        usize::MAX
    } else {
        opts.parity_cap
    };
    let mut total = 0usize;
    let mut hits = 0usize;
    let mut missed: BTreeMap<String, usize> = BTreeMap::new();
    let mut mismatches: Vec<String> = Vec::new();
    let mut mismatch_count = 0usize;
    let mut sample: Vec<(u64, [u8; 16], u8)> = Vec::new();

    for slice in slices {
        let buf = &slice.bytes;
        let mut pos = 0usize;
        while pos < buf.len() {
            let win = &buf[pos..buf.len().min(pos + 16)];
            let addr = Address::new(DEFAULT_RAM_SPACE, slice.va.wrapping_add(pos as u64));
            if let Some(h) = hot_isa.decode_hot_only(addr, win, ctx) {
                if hits < parity_cap {
                    let r = ref_isa.decode(addr, win, ctx).expect("ref decode");
                    if dump {
                        if let Err(msg) = check_parity(
                            label,
                            ref_isa.info(),
                            addr,
                            &win[..usize::from(h.len)],
                            &h,
                            &r,
                            opts.is_rv,
                        ) {
                            mismatch_count += 1;
                            if mismatches.len() < 20 {
                                mismatches.push(msg);
                            }
                        }
                    } else {
                        assert_hot_matches_ref(
                            label,
                            ref_isa.info(),
                            addr,
                            &win[..usize::from(h.len)],
                            &h,
                            &r,
                            ParityCheckOpts {
                                check_display: true,
                                is_rv: opts.is_rv,
                            },
                        );
                    }
                }
                if sample.len() < 100_000 {
                    let mut arr = [0u8; 16];
                    arr[..win.len()].copy_from_slice(win);
                    sample.push((addr.offset, arr, win.len() as u8));
                }
                hits += 1;
                total += 1;
                pos += usize::from(h.len.max(1));
            } else if let Ok(r) = ref_isa.decode(addr, win, ctx) {
                if dump {
                    *missed.entry(r.mnemonic.clone()).or_insert(0) += 1;
                }
                if sample.len() < 100_000 {
                    let mut arr = [0u8; 16];
                    arr[..win.len()].copy_from_slice(win);
                    sample.push((addr.offset, arr, win.len() as u8));
                }
                total += 1;
                pos += usize::from(r.len.max(1));
            } else {
                pos += opts.stride;
            }
        }
    }

    let t0 = Instant::now();
    for &(va, ref arr, n) in &sample {
        let _d = ref_isa.decode(
            Address::new(DEFAULT_RAM_SPACE, va),
            &arr[..usize::from(n)],
            ctx,
        );
    }
    let ref_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    for &(va, ref arr, n) in &sample {
        let _d = hot_isa.decode(
            Address::new(DEFAULT_RAM_SPACE, va),
            &arr[..usize::from(n)],
            ctx,
        );
    }
    let hot_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let speedup = ref_ms / hot_ms.max(0.001);
    let pct = 100.0 * (hits as f64) / (total.max(1) as f64);
    println!(
        "[hot_kernel] {label}: {hits}/{total} ({pct:.2}%), ref={ref_ms:.2}ms hot={hot_ms:.2}ms speedup={speedup:.2}x (n={})",
        sample.len()
    );
    if dump && !mismatches.is_empty() {
        println!("  MISMATCHES ({mismatch_count} total):");
        for m in &mismatches {
            println!("    {m}");
        }
    }
    if dump && !missed.is_empty() {
        let mut rows: Vec<(usize, String)> = missed.into_iter().map(|(k, v)| (v, k)).collect();
        rows.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (c, m) in rows.into_iter().take(25) {
            println!(
                "  miss {c:7} ({:4.2}%) {m}",
                100.0 * (c as f64) / (total as f64)
            );
        }
    }
    assert_eq!(
        mismatch_count, 0,
        "{label}: found {mismatch_count} hot_isa mismatches"
    );
    MeasureResult { hits, total }
}

#[test]
fn x86_64_long_mode_rejects_legacy_ud_and_decodes_addrsize_movsxd() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");
    let isa = reg
        .load_language_with_config("x86:LE:64:default", Some("gcc"), true)
        .expect("x86_64");
    let ctx = isa.default_context();
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x1000);
    for bad in [
        &[0x67, 0x37][..],
        &[0x67, 0x3f],
        &[0x67, 0x27],
        &[0x67, 0x2f],
        &[0x67, 0xce],
        &[0x67, 0xd4, 0x00],
        &[0x67, 0xd5, 0x00],
        &[0x67, 0xd6],
        &[0xea, 0x01, 0x02, 0x03, 0x04, 0x11, 0x22],
        &[0x67, 0x9a, 0x01, 0x02, 0x03, 0x04, 0x11, 0x22],
    ] {
        assert!(
            isa.decode(addr, bad, ctx).is_err(),
            "expected #UD/NoMatch in 64-bit mode for {bad:02x?}"
        );
    }
    let m1 = isa.decode(addr, &[0x63, 0xfa], ctx).expect("movsxd");
    assert_eq!(m1.len, 2);
    assert_eq!(m1.mnemonic, "MOVSXD");
    let m2 = isa
        .decode(addr, &[0x67, 0x63, 0xfa], ctx)
        .expect("67 movsxd");
    assert_eq!(m2.len, 3);
    assert_eq!(m2.mnemonic, "MOVSXD");
    assert_eq!(m2.ops, m1.ops);
}

#[test]
fn hot_isa_real_kernel_coverage_and_parity() {
    let Some(sla_dir) = env::var_os("GONDELI_GHIDRA_SLA_DIR") else {
        return;
    };
    let kernels = env::var_os("GONDELI_KERNELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../gondeli-tools/kernels")
        });
    if !kernels.is_dir() {
        return;
    }
    let mut reg = LanguageRegistry::new();
    reg.scan_processors_dir(Path::new(&sla_dir)).expect("scan");

    let a64_ref = reg
        .load_language_with_config("AARCH64:LE:64:v8A", None, true)
        .expect("a64");
    let a64_hot = a64_ref.with_hot_isa(true);
    let actx = a64_ref.default_context();
    let vm_a64 = std::fs::read(kernels.join("vmlinux-aarch64")).expect("vmlinux-a64");
    let a64_text = extract_elf_text(&vm_a64, false);
    let a64_exec = extract_elf_text(&vm_a64, true);
    let res = measure_slices(
        "vmlinux-aarch64 .text",
        &a64_ref,
        &a64_hot,
        actx,
        &a64_text,
        MeasureOpts {
            stride: 4,
            is_rv: false,
            parity_cap: 100_000,
        },
    );
    assert!(res.total > 100_000 && (res.hits as f64) / (res.total as f64) >= 0.926);
    let _m = measure_slices(
        "vmlinux-aarch64 SHF_EXECINSTR",
        &a64_ref,
        &a64_hot,
        actx,
        &a64_exec,
        MeasureOpts {
            stride: 4,
            is_rv: false,
            parity_cap: 1_000,
        },
    );
    let img_a64 = std::fs::read(kernels.join("Image-aarch64")).expect("Image-a64");
    if let (Some(t), Some(base_va)) =
        (a64_text.first(), a64_exec.iter().map(|s| s.va).min())
        && let Some(rel) = t.va.checked_sub(base_va).and_then(|d| usize::try_from(d).ok()) // HYGIENE: bounds-checked image slice
        && let Some(end) = rel.checked_add(t.bytes.len())
        && let Some(span) = img_a64.get(rel..end)
    {
        let label = format!("Image-aarch64 .text span ({rel:#x}..{end:#x})");
        let _m = measure_slices(
            &label,
            &a64_ref,
            &a64_hot,
            actx,
            &[ElfSlice {
                va: t.va,
                bytes: span.to_vec(),
            }],
            MeasureOpts {
                stride: 4,
                is_rv: false,
                parity_cap: 1_000,
            },
        );
    }
    let _m = measure_slices(
        "Image-aarch64 raw (0..end)",
        &a64_ref,
        &a64_hot,
        actx,
        &[ElfSlice {
            va: 0xffff_8000_8000_0000,
            bytes: img_a64,
        }],
        MeasureOpts {
            stride: 4,
            is_rv: false,
            parity_cap: 1_000,
        },
    );

    if env::var_os("GNDLI_HOT_ALL").is_some() {
        let x64_ref = reg
            .load_language_with_config("x86:LE:64:default", Some("gcc"), true)
            .expect("x64");
        let x64_hot = x64_ref.with_hot_isa(true);
        let xctx = x64_ref.default_context();
        let vm_x64 = std::fs::read(kernels.join("vmlinux-x86_64")).expect("vmlinux-x64");
        let _m = measure_slices(
            "vmlinux-x86_64 .text",
            &x64_ref,
            &x64_hot,
            xctx,
            &extract_elf_text(&vm_x64, false),
            MeasureOpts {
                stride: 1,
                is_rv: false,
                parity_cap: 20_000,
            },
        );

        let rv_ref = reg
            .load_language_with_config("RISCV:LE:64:default", Some("gcc"), true)
            .expect("rv64");
        let rv_hot = rv_ref.with_hot_isa(true);
        let rctx = rv_ref.default_context();
        let vm_rv = std::fs::read(kernels.join("vmlinux-riscv64")).expect("vmlinux-rv");
        let rv_text = extract_elf_text(&vm_rv, false);
        let rv_exec = extract_elf_text(&vm_rv, true);
        let rres = measure_slices(
            "vmlinux-riscv64 .text",
            &rv_ref,
            &rv_hot,
            rctx,
            &rv_text,
            MeasureOpts {
                stride: 2,
                is_rv: true,
                parity_cap: 100_000,
            },
        );
        assert!(rres.total > 100_000 && (rres.hits as f64) / (rres.total as f64) >= 0.95);
        let img_rv = std::fs::read(kernels.join("Image-riscv64")).expect("Image-rv");
        if let (Some(t), Some(base_va)) =
            (rv_text.first(), rv_exec.iter().map(|s| s.va).min())
            && let Some(rel) = t.va.checked_sub(base_va).and_then(|d| usize::try_from(d).ok()) // HYGIENE: bounds-checked image slice
            && let Some(end) = rel.checked_add(t.bytes.len())
            && let Some(span) = img_rv.get(rel..end)
        {
            let label = format!("Image-riscv64 .text span ({rel:#x}..{end:#x})");
            let _m = measure_slices(
                &label,
                &rv_ref,
                &rv_hot,
                rctx,
                &[ElfSlice {
                    va: t.va,
                    bytes: span.to_vec(),
                }],
                MeasureOpts {
                    stride: 2,
                    is_rv: true,
                    parity_cap: 1_000,
                },
            );
        }

        let arm_ref = reg
            .load_language_with_config("ARM:LE:32:v8", None, true)
            .expect("arm");
        let arm_hot = arm_ref.with_hot_isa(true);
        let mut tctx = arm_ref.default_context();
        arm_ref
            .info()
            .set_context_field(&mut tctx, "TMode", 1)
            .expect("TMode=1");
        let vm_arm = std::fs::read(kernels.join("vmlinux-arm")).expect("vmlinux-arm");
        let arm_text = extract_elf_text(&vm_arm, false);
        let ares = measure_slices(
            "vmlinux-arm .text (Thumb-2)",
            &arm_ref,
            &arm_hot,
            tctx,
            &arm_text,
            MeasureOpts {
                stride: 2,
                is_rv: false,
                parity_cap: 50_000,
            },
        );
        assert!(ares.hits > 100_000, "expected >100k Thumb hot_isa hits");
    }
}
