//! Regression tests for [`SoftMmu::restore_dirty_report`] code-page coherence.

#![forbid(unsafe_code)]

use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{DirtyRestoreReport, PAGE_SIZE, PagePerm, SoftMmu};

const RAM: AddressSpaceId = AddressSpaceId(0);
const DATA_ADDR: u64 = 0x1000_0000;
const CODE_ADDR: u64 = 0x2000_0000;
const RWX_ADDR: u64 = 0x3000_0000;
const NEW_RWX_ADDR: u64 = 0x4000_0000;

fn ram(offset: u64) -> Address {
    Address::new(RAM, offset)
}

#[test]
fn restore_dirty_report_pure_data_is_false() {
    let mut mmu = SoftMmu::new();
    mmu.map_range(ram(DATA_ADDR), PAGE_SIZE as u64, PagePerm::RW)
        .expect("map data");
    mmu.write_bytes(ram(DATA_ADDR), &[0x11, 0x22, 0x33, 0x44])
        .expect("init data");
    mmu.map_range(ram(CODE_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map code");
    mmu.mark_code_range(ram(CODE_ADDR), 16).expect("mark code");

    mmu.begin_dirty_log();
    mmu.write_bytes(ram(DATA_ADDR), &[0xAA, 0xBB, 0xCC, 0xDD])
        .expect("dirty data");

    let report = mmu.restore_dirty_report(true);
    assert_eq!(
        report,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: false,
        }
    );
    let mut buf = [0u8; 4];
    mmu.read_bytes(ram(DATA_ADDR), &mut buf).expect("read data");
    assert_eq!(buf, [0x11, 0x22, 0x33, 0x44]);

    // Subsequent clean restore stays empty and false while keeping logging active.
    assert_eq!(
        mmu.restore_dirty_report(false),
        DirtyRestoreReport {
            pages_restored: 0,
            touched_code_page: false,
        }
    );
    assert!(!mmu.dirty_log().is_active());
}

#[test]
fn restore_dirty_report_catches_jit_drained_smc() {
    let mut mmu = SoftMmu::new();
    mmu.map_range(ram(CODE_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map code");
    mmu.write_bytes(ram(CODE_ADDR), &[0x90, 0x90, 0x90, 0xC3])
        .expect("write code");
    mmu.mark_code_range(ram(CODE_ADDR), 4).expect("mark code");

    mmu.begin_dirty_log();
    mmu.write_bytes(ram(CODE_ADDR), &[0xCC, 0x90, 0x90, 0xC3])
        .expect("smc write");
    assert!(mmu.has_smc_events());

    // Simulate the JIT draining smc_events and clearing IN_CODE_CACHE mid-run.
    let drained = mmu.drain_smc_events();
    assert!(!drained.is_empty());
    mmu.clear_code_range(ram(CODE_ADDR), 4)
        .expect("clear code mark");
    assert!(!mmu.has_smc_events());

    let report = mmu.restore_dirty_report(true);
    assert_eq!(
        report,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );
    let mut buf = [0u8; 4];
    mmu.read_bytes(ram(CODE_ADDR), &mut buf).expect("read code");
    assert_eq!(buf, [0x90, 0x90, 0x90, 0xC3]);
}

#[test]
fn restore_dirty_report_catches_newly_written_and_executed_rwx_pages() {
    let mut mmu = SoftMmu::new();
    mmu.map_range(ram(RWX_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map rwx");

    // Case A: pre-mapped uncompiled RWX page written & marked executable mid-run.
    mmu.begin_dirty_log();
    mmu.write_bytes(ram(RWX_ADDR), &[0xC3]).expect("write rwx");
    mmu.mark_code_range(ram(RWX_ADDR), 1).expect("mark rwx");
    assert!(!mmu.has_smc_events());
    let report = mmu.restore_dirty_report(true);
    assert_eq!(
        report,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );

    // Case B: brand-new RWX page mapped, written, and executed mid-run (prev_page is None).
    mmu.map_range(ram(NEW_RWX_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map new rwx");
    mmu.write_bytes(ram(NEW_RWX_ADDR), &[0xC3])
        .expect("write new rwx");
    mmu.mark_code_range(ram(NEW_RWX_ADDR), 1)
        .expect("mark new rwx");
    assert!(!mmu.has_smc_events());
    let report_new = mmu.restore_dirty_report(true);
    assert_eq!(
        report_new,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );

    // Case C: brand-new RWX page mapped, executed, then unmapped before restore.
    mmu.map_range(ram(NEW_RWX_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("remap new rwx");
    mmu.write_bytes(ram(NEW_RWX_ADDR), &[0xC3])
        .expect("write remapped rwx");
    mmu.mark_code_range(ram(NEW_RWX_ADDR), 1)
        .expect("mark remapped rwx");
    mmu.unmap_range(ram(NEW_RWX_ADDR), PAGE_SIZE as u64)
        .expect("unmap remapped rwx");
    let report_unmap = mmu.restore_dirty_report(true);
    assert_eq!(
        report_unmap,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );
}

#[test]
fn restore_dirty_report_catches_queued_smc_and_delegates() {
    let mut mmu = SoftMmu::new();
    mmu.map_range(ram(DATA_ADDR), PAGE_SIZE as u64, PagePerm::RW)
        .expect("map data");

    mmu.begin_dirty_log();
    mmu.record_code_space_invalidation(RAM);
    let report = mmu.restore_dirty_report(true);
    assert_eq!(
        report,
        DirtyRestoreReport {
            pages_restored: 0,
            touched_code_page: true,
        }
    );
    assert!(!mmu.has_smc_events());

    // Legacy `restore_dirty` delegates cleanly.
    mmu.write_bytes(ram(DATA_ADDR), &[0x55])
        .expect("write data");
    assert_eq!(mmu.restore_dirty(false), 1);
}

#[test]
fn restore_dirty_report_catches_cleared_rwx_drained_space_inv_and_clear_space() {
    // (a) Uncompiled RWX page written A -> mark_code_range -> overwritten B (SMC) ->
    //     drain_smc_events + clear_code_range before restore_dirty_report.
    let mut mmu = SoftMmu::new();
    mmu.map_range(ram(RWX_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map rwx");
    mmu.begin_dirty_log();
    mmu.write_bytes(ram(RWX_ADDR), &[0x90]).expect("write A");
    mmu.mark_code_range(ram(RWX_ADDR), 1).expect("mark A");
    mmu.write_bytes(ram(RWX_ADDR), &[0xC3]).expect("write B");
    assert!(!mmu.drain_smc_events().is_empty());
    mmu.clear_code_range(ram(RWX_ADDR), 1).expect("clear A");
    assert!(!mmu.has_smc_events());
    let rep_a = mmu.restore_dirty_report(true);
    assert_eq!(
        rep_a,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );

    // (b) record_code_space_invalidation followed by drain_smc_events mid-run.
    mmu.record_code_space_invalidation(RAM);
    assert!(!mmu.drain_smc_events().is_empty());
    assert!(!mmu.has_smc_events());
    let rep_b = mmu.restore_dirty_report(true);
    assert_eq!(
        rep_b,
        DirtyRestoreReport {
            pages_restored: 0,
            touched_code_page: true,
        }
    );

    // (c) clear_space on a space holding a code-marked page sets touched_code_page = true,
    //     while clear_space on a data-only space leaves it false.
    let other_space = AddressSpaceId(1);
    mmu.map_range(
        Address::new(other_space, DATA_ADDR),
        PAGE_SIZE as u64,
        PagePerm::RW,
    )
    .expect("map other data");
    let _reset = mmu.restore_dirty_report(false);
    mmu.map_range(
        Address::new(other_space, DATA_ADDR),
        PAGE_SIZE as u64,
        PagePerm::RW,
    )
    .expect("remap other data");
    mmu.begin_dirty_log();
    mmu.clear_space(other_space);
    assert_eq!(
        mmu.restore_dirty_report(true),
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: false,
        }
    );
    assert!(mmu.page_data_slice(other_space, DATA_ADDR >> 12).is_some());

    mmu.stop_dirty_log();
    mmu.map_range(ram(CODE_ADDR), PAGE_SIZE as u64, PagePerm::RWX)
        .expect("map code");
    mmu.mark_code_range(ram(CODE_ADDR), 4).expect("mark code");
    mmu.begin_dirty_log();
    mmu.clear_space(RAM);
    let ram_report = mmu.restore_dirty_report(false);
    assert!(ram_report.pages_restored >= 1);
    assert!(ram_report.touched_code_page);
    assert!(mmu.page_data_slice(RAM, CODE_ADDR >> 12).is_some());

    // (d) clear_all_code_bits does NOT mark evicted_code_page on an empty/clean space.
    mmu.clear_space(RAM);
    let _drained = mmu.drain_smc_events();
    mmu.begin_dirty_log();
    mmu.clear_all_code_bits(RAM);
    assert_eq!(
        mmu.restore_dirty_report(false),
        DirtyRestoreReport {
            pages_restored: 0,
            touched_code_page: false,
        }
    );
}

#[test]
fn mark_code_range_does_not_dirty_log_but_preserves_smc_and_cow_isolation() {
    let mut mmu = SoftMmu::new();
    let ps = PAGE_SIZE as u64;
    let code_pfn = CODE_ADDR >> 12;
    let code_bit = PagePerm::IN_CODE_CACHE.bits();
    mmu.map_range(ram(CODE_ADDR), ps, PagePerm::RX | PagePerm::INIT)
        .expect("map rx code");
    mmu.write_bytes_raw(ram(CODE_ADDR), &[0x90, 0x90, 0x90, 0xC3], true)
        .expect("seed code");
    mmu.map_range(ram(DATA_ADDR), ps, PagePerm::RW | PagePerm::INIT)
        .expect("map data");
    mmu.write_bytes(ram(DATA_ADDR), &[0x11, 0x22])
        .expect("seed data");
    mmu.map_range(ram(RWX_ADDR), ps, PagePerm::RWX | PagePerm::INIT)
        .expect("map rwx");
    mmu.write_bytes(ram(RWX_ADDR), &[0x41, 0x42])
        .expect("seed rwx");
    let _drained = mmu.drain_smc_events();

    let snap = mmu.snapshot();
    let base_digest = mmu.content_digest();
    let cloned_before = mmu.clone();
    mmu.begin_dirty_log();

    // 1. Marking read-only code while dirty-logging must not dirty-log or flush on restore,
    //    must keep `IN_CODE_CACHE` after restore, and must not change `content_digest` or `snap`.
    mmu.mark_code_range(ram(CODE_ADDR), 4).expect("mark code");
    assert!(mmu.dirty_log().is_empty());
    assert_eq!(mmu.content_digest(), base_digest);
    mmu.write_bytes(ram(DATA_ADDR), &[0xEE, 0xFF])
        .expect("write data");
    let rep_clean = mmu.restore_dirty_report(true);
    assert_eq!(
        rep_clean,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: false,
        }
    );
    let perms = mmu
        .page_perm_slice(RAM, code_pfn)
        .expect("code perms present");
    assert!(perms[0..4].iter().all(|&p| (p & code_bit) != 0));
    assert!(
        cloned_before
            .page_perm_slice(RAM, code_pfn)
            .expect("clone perms")[0..4]
            .iter()
            .all(|&p| (p & code_bit) == 0)
    );

    // 2. Marking RWX code without dirty-logging, then mutating it in the same iteration,
    //    still records the page with `IN_CODE_CACHE`, emits SMC, and sets `touched_code_page`.
    mmu.mark_code_range(ram(RWX_ADDR), 2).expect("mark rwx");
    assert!(mmu.dirty_log().is_empty());
    mmu.write_bytes(ram(RWX_ADDR), &[0xCC, 0x42])
        .expect("smc after mark");
    assert!(mmu.has_smc_events());
    assert_eq!(mmu.dirty_log().len(), 1);
    let rep_same = mmu.restore_dirty_report(true);
    assert_eq!(
        rep_same,
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );
    let mut rwx_back = [0u8; 2];
    mmu.read_bytes(ram(RWX_ADDR), &mut rwx_back)
        .expect("read rwx back");
    assert_eq!(rwx_back, [0x41, 0x42]);

    // 3. Mutating an already-marked code page in a later iteration still sets `touched_code_page`.
    mmu.write_bytes(ram(RWX_ADDR), &[0xDD, 0x42])
        .expect("smc later iter");
    assert!(mmu.has_smc_events());
    assert_eq!(
        mmu.restore_dirty_report(true),
        DirtyRestoreReport {
            pages_restored: 1,
            touched_code_page: true,
        }
    );

    // 4. `protect_range` stripping EXEC, `map_range`, `unmap_range`, and `clear_space` over a
    //    page marked during dirty-logging all report `touched_code_page == true` and restore.
    mmu.protect_range(ram(CODE_ADDR), ps, PagePerm::R | PagePerm::INIT)
        .expect("strip exec");
    assert!(mmu.has_smc_events());
    assert!(mmu.restore_dirty_report(true).touched_code_page);
    assert_ne!(
        mmu.page_perm_slice(RAM, code_pfn).expect("rx restored")[0] & PagePerm::EXEC.bits(),
        0
    );

    mmu.map_range(ram(CODE_ADDR), ps, PagePerm::RW | PagePerm::INIT)
        .expect("remap over code");
    assert!(mmu.has_smc_events());
    assert!(mmu.restore_dirty_report(true).touched_code_page);

    mmu.unmap_range(ram(CODE_ADDR), ps)
        .expect("unmap marked code");
    assert!(mmu.has_smc_events());
    assert!(mmu.restore_dirty_report(true).touched_code_page);

    mmu.clear_space(RAM);
    assert!(mmu.has_smc_events());
    assert!(mmu.restore_dirty_report(true).touched_code_page);
    let mut code_back = [0u8; 4];
    mmu.read_bytes(ram(CODE_ADDR), &mut code_back)
        .expect("code bytes intact");
    assert_eq!(code_back, [0x90, 0x90, 0x90, 0xC3]);

    // 5. `clear_all_code_bits` on a live marked page still reports `touched_code_page == true`.
    mmu.clear_all_code_bits(RAM);
    let rep_clear_all = mmu.restore_dirty_report(true);
    assert!(rep_clear_all.pages_restored >= 1);
    assert!(rep_clear_all.touched_code_page);

    // 6. Full snapshot restore preserves original unmarked snapshot permissions.
    mmu.restore(&snap);
    assert!(
        mmu.page_perm_slice(RAM, code_pfn).expect("snap code perms")[0..4]
            .iter()
            .all(|&p| (p & code_bit) == 0)
    );
}
