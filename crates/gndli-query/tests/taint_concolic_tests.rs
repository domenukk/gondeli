//! Tests for `G23` `Taint -> Concolic` bridge and crypto/LUT auto-concretization.

use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use gndli_core::{Address, ShadowTagMode};
use gndli_emu::{Emulator, PagePerm};
use gndli_query::{
    PureRustBvSolver, SymSolver, SymTarget, TaintConcolicConfig, Z3CliSolver, extract_taint_seed,
    taint_concolic_from_emu,
};
use gndli_sleigh::LanguageRegistry;

fn resolve_sla_dir() -> Option<PathBuf> {
    env::var_os("GONDELI_SLEIGH_DIR")
        .or_else(|| env::var_os("GONDELI_GHIDRA_SLA_DIR"))
        .map(PathBuf::from)
        .filter(|p| p.is_dir())
}

fn has_z3() -> bool {
    match Command::new("z3").arg("-version").output() {
        Ok(o) => o.status.success(),
        Err(_e) => false,
    }
}

#[test]
fn taint_seed_extraction_and_lut_auto_concretization_with_replay() {
    let Some(sla_dir) = resolve_sla_dir() else {
        return;
    };
    let cache_dir = env::temp_dir().join("gndli_query_test_isa_cache");
    let isa = Arc::new(
        LanguageRegistry::load_or_refresh_cached(
            &sla_dir,
            &cache_dir,
            "x86:LE:64:default",
            Some("gcc"),
        )
        .expect("load x86_64"),
    );
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x1000),
            0x1000,
            PagePerm::RX | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x30000),
            0x1000,
            PagePerm::R | PagePerm::INIT,
        )
        .unwrap();
    // 256-byte bijective S-box at 0x30000: sbox[i] = i ^ 0xa5.
    let mut sbox = [0u8; 256];
    for (i, slot) in sbox.iter_mut().enumerate() {
        *slot = (i as u8) ^ 0xa5;
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x30000), &sbox, true)
        .unwrap();

    // Concrete input buffer at 0x20000: [0x10, 0x00] (only byte 0 and byte 1 are tainted).
    // 0x1000: movzx eax, byte ptr [rdi]     (0f b6 07)
    // 0x1003: movzx eax, byte ptr [rbx+rax] (0f b6 04 03)  ; S-box lookup! rbx = 0x30000
    // 0x1007: cmp al, 0xb5                  (3c b5)        ; sbox[0x10] = 0x10 ^ 0xa5 = 0xb5
    // 0x1009: jne fail                      (75 09)        ; -> 0x1014
    // 0x100b: movzx eax, byte ptr [rdi+1]   (0f b6 47 01)  ; second tainted byte
    // 0x100f: cmp al, 0x42                  (3c 42)        ; must solve byte 1 == 0x42!
    // 0x1011: jne fail                      (75 01)        ; -> 0x1014
    // 0x1013: ret                           (c3)           ; WIN
    // 0x1014: ret                           (c3)           ; FAIL
    let code: Vec<u8> = vec![
        0x0f, 0xb6, 0x07, // movzx eax, byte [rdi]
        0x0f, 0xb6, 0x04, 0x03, // movzx eax, byte [rbx + rax]
        0x3c, 0xb5, // cmp al, 0xb5
        0x75, 0x09, // jne 0x1014
        0x0f, 0xb6, 0x47, 0x01, // movzx eax, byte [rdi + 1]
        0x3c, 0x42, // cmp al, 0x42
        0x75, 0x01, // jne 0x1014
        0xc3, // ret (WIN)
        0xc3, // ret (FAIL)
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x1000), &code, true)
        .unwrap();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x20000), &[0x10, 0x00], true)
        .unwrap();
    emu.set_reg("RDI", 0x20000).unwrap();
    emu.set_reg("RBX", 0x30000).unwrap();
    emu.set_pc(Address::new(ram, 0x1000));

    // Shadow mode Off yields empty seed.
    let empty_seed = extract_taint_seed(
        emu.shadow(),
        isa.info(),
        ram,
        &TaintConcolicConfig::default(),
    );
    assert!(empty_seed.symbolic_regs.is_empty());
    assert!(empty_seed.symbolic_mem_ranges.is_empty());

    // Enable BitExact shadow and taint only [0x20000..0x20002) plus low byte of RCX (CL).
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    emu.shadow_mut().set_mem_range(0x20000, 2, 1);
    let cl_off = isa.info().registers.by_name("CL").unwrap().offset as usize;
    emu.shadow_mut().set_reg_byte(cl_off, 1);
    // Also taint RSP and confirm `skip_sp_and_pc` ignores it.
    let rsp_off = isa.info().registers.by_name("RSP").unwrap().offset as usize;
    emu.shadow_mut().set_reg_range(rsp_off, 8, 1);

    let seed = extract_taint_seed(
        emu.shadow(),
        isa.info(),
        ram,
        &TaintConcolicConfig::default(),
    );
    assert_eq!(seed.symbolic_regs, vec!["CL".to_string()]);
    assert_eq!(seed.symbolic_mem_ranges.len(), 1);
    assert_eq!(seed.symbolic_mem_ranges[0].addr, Address::new(ram, 0x20000));
    assert_eq!(seed.symbolic_mem_ranges[0].len, 2);

    // BitExact ignores `tag_mask` on registers (matching memory pages).
    let masked_cfg = TaintConcolicConfig {
        tag_mask: Some(0x10),
        ..Default::default()
    };
    let masked = extract_taint_seed(emu.shadow(), isa.info(), ram, &masked_cfg);
    assert_eq!(masked.symbolic_regs, vec!["CL".to_string()]);
    assert_eq!(masked.symbolic_mem_ranges.len(), 1);

    // Partial taint on byte 2 of RCX selects narrowest enclosing register (ECX, not RCX),
    // and alias double-counting does not inflate `truncated_regs`.
    emu.shadow_mut().set_reg_byte(cl_off, 0);
    emu.shadow_mut().set_reg_byte(cl_off + 2, 1);
    let partial = extract_taint_seed(
        emu.shadow(),
        isa.info(),
        ram,
        &TaintConcolicConfig::default(),
    );
    assert_eq!(partial.symbolic_regs, vec!["ECX".to_string()]);
    let rdx_off = isa.info().registers.by_name("RDX").unwrap().offset as usize;
    emu.shadow_mut().set_reg_range(rdx_off, 8, 1);
    let reg_cap = extract_taint_seed(
        emu.shadow(),
        isa.info(),
        ram,
        &TaintConcolicConfig {
            max_symbolic_regs: 1,
            ..Default::default()
        },
    );
    assert_eq!(reg_cap.symbolic_regs.len(), 1);
    assert_eq!(reg_cap.truncated_regs, 1);
    emu.shadow_mut().set_reg_byte(cl_off + 2, 0);
    emu.shadow_mut().set_reg_range(rdx_off, 8, 0);

    // Clear CL taint before concolic run, verify truncation cap works too.
    let cap_cfg = TaintConcolicConfig {
        max_symbolic_bytes: 1,
        ..Default::default()
    };
    let capped = extract_taint_seed(emu.shadow(), isa.info(), ram, &cap_cfg);
    assert_eq!(capped.total_tainted_mem_bytes, 2);
    assert_eq!(capped.truncated_mem_bytes, 1);
    assert_eq!(capped.symbolic_mem_ranges[0].len, 1);

    emu.shadow_mut().set_reg_byte(cl_off, 0);
    let digest_before = emu.state_digest();
    let cfg = TaintConcolicConfig::default();
    let win = Address::new(ram, 0x1013);

    let mut solvers: Vec<(&str, Box<dyn SymSolver>)> =
        vec![("pure", Box::new(PureRustBvSolver::default()))];
    if has_z3() {
        solvers.push(("z3", Box::new(Z3CliSolver::from_path())));
    }
    for (name, solver) in &solvers {
        let rep = taint_concolic_from_emu(
            &emu,
            emu.shadow(),
            &isa,
            SymTarget::Site(win),
            solver.as_ref(),
            &cfg,
        )
        .expect("taint_concolic_from_emu");
        assert_eq!(
            emu.state_digest(),
            digest_before,
            "{name}: emulator mutated"
        );
        assert!(
            !rep.concretized_sites.is_empty(),
            "{name}: expected S-box LUT load to be auto-concretized"
        );
        assert_eq!(
            rep.concretized_sites[0].table_base,
            Address::new(ram, 0x30000)
        );
        assert_eq!(rep.concretized_sites[0].distinct_table_bytes, 256);
        assert_eq!(rep.concretized_sites[0].concrete_value, 0xb5);
        assert!(rep.concretized_sites[0].index_pinned);
        let lw =
            rep.live.verified_witnesses().next().unwrap_or_else(|| {
                panic!("{name}: expected replay-verified witness: {:?}", rep.live)
            });
        assert_eq!(lw.mem_writes[0].bytes, vec![0x10, 0x42]);
    }

    // Writable or tainted table must NOT be auto-concretized.
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x40000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x40000), &sbox, true)
        .unwrap();
    emu.set_reg("RBX", 0x40000).unwrap();
    let rw_rep = taint_concolic_from_emu(
        &emu,
        emu.shadow(),
        &isa,
        SymTarget::Site(win),
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("rw_emu");
    assert!(rw_rep.concretized_sites.is_empty());

    emu.set_reg("RBX", 0x30000).unwrap();
    emu.shadow_mut().set_mem_range(0x30010, 1, 1);
    let tt_rep = taint_concolic_from_emu(
        &emu,
        emu.shadow(),
        &isa,
        SymTarget::Site(win),
        &PureRustBvSolver::default(),
        &cfg,
    )
    .expect("taint_tbl_emu");
    assert!(tt_rep.concretized_sites.is_empty());
}
