// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-8 integration tests for `SharedRamRegion`, `SoftMmu` shared-RAM routing and TLB/snapshot
//! isolation, `AsanLite` `SanitizerFastFilter` wiring, and `FEAT_PAC` `CALLOTHER` dispatch.

use std::sync::Arc;
use std::thread;

use gndli_core::{Address, AddressSpaceId, Endianness, MmuMode};
use gndli_emu::{
    AsanLite, MemAccessFault, MemFaultKind, PacAlgorithm, PacKey, PacState, PagePerm,
    PhysReadCallback, PhysWriteCallback, SanitizerKind, SharedRamRegion, SharedRamSnapshot,
    SoftMmu, VaAccess, VaTranslation, VaTranslator, autda, autia, pacda, pacga, pacia,
    try_eval_pac_userop, xpacd, xpaci,
};

const RAM: AddressSpaceId = AddressSpaceId(0);

#[test]
fn shared_ram_multi_thread_coherence_and_cas() {
    let region = SharedRamRegion::new(16 * 1024 * 1024);
    assert_eq!(region.materialized_page_count(), 0);
    let region2 = SharedRamRegion::new(4096);
    assert!(region2.id() > region.id());

    // 4 threads performing 250 CAS increments each on a shared u64 counter -> exact 1000.
    let mut handles = Vec::new();
    for _ in 0..4 {
        let r = region.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..250 {
                loop {
                    let mut raw = [0u8; 8];
                    r.read_bytes(0x1000, &mut raw).expect("read");
                    let cur = u64::from_le_bytes(raw);
                    let res = r
                        .compare_exchange_u64(0x1000, cur, cur + 1, Endianness::Little)
                        .expect("cas64");
                    if res.succeeded {
                        break;
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("thread");
    }
    let mut raw = [0u8; 8];
    region.read_bytes(0x1000, &mut raw).expect("read final");
    assert_eq!(u64::from_le_bytes(raw), 1_000);
    assert_eq!(region.materialized_page_count(), 1);

    // Big-endian u32 CAS + mismatch.
    let ok = region
        .compare_exchange_u32(0x2000, 0, 0x1234_5678, Endianness::Big)
        .expect("cas32");
    assert!(ok.succeeded);
    assert_eq!(ok.previous, 0);
    let miss = region
        .compare_exchange_u32(0x2000, 0, 0xdead_beef, Endianness::Big)
        .expect("cas32 miss");
    assert!(!miss.succeeded);
    assert_eq!(miss.previous, 0x1234_5678);
    let mut be = [0u8; 4];
    region.read_bytes(0x2000, &mut be).expect("read be");
    assert_eq!(be, [0x12, 0x34, 0x56, 0x78]);
}

#[test]
fn shared_ram_softmmu_routing_no_tlb_and_snapshot_isolation() {
    let shared = SharedRamRegion::new(0x4000);
    let mut core0 = SoftMmu::new();
    let mut core1 = SoftMmu::new();
    assert!(!core0.has_shared_ram());
    assert!(core0.shared_ram_regions().is_empty());

    // Map private page right below and above shared RAM.
    core0
        .map_range(
            Address::new(RAM, 0x0),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map priv lo");
    core0
        .map_range(
            Address::new(RAM, 0x5000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map priv hi");
    core0
        .attach_shared_ram(RAM, 0x1000, shared.clone())
        .expect("attach 0");
    core1
        .attach_shared_ram(RAM, 0x8000, shared.clone())
        .expect("attach 1");

    // Overlapping attachment rejected.
    let dup = SharedRamRegion::new(0x1000);
    assert_eq!(
        core0.attach_shared_ram(RAM, 0x2000, dup),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, 0x2000),
            kind: MemFaultKind::PermissionDenied,
        })
    );
    // Overflowing attachment rejected.
    let huge = SharedRamRegion::new(0x2000);
    assert_eq!(
        core0.attach_shared_ram(RAM, u64::MAX - 0x100, huge),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, u64::MAX - 0x100),
            kind: MemFaultKind::AddressOverflow,
        })
    );

    // Cross-core write visibility and cross-boundary private|shared write.
    core0
        .write_bytes(Address::new(RAM, 0x0ffe), &[0xaa, 0xbb, 0xcc, 0xdd])
        .expect("cross write");
    let mut seen = [0u8; 2];
    core1
        .read_bytes(Address::new(RAM, 0x8000), &mut seen)
        .expect("core1 read");
    assert_eq!(seen, [0xcc, 0xdd]);

    // Shared-RAM pages MUST NEVER enter fast_page_read, fast_page_write, or resolve_wasm_tlb_page.
    assert!(core0.fast_page_read(RAM, 1).is_none());
    assert!(core0.fast_page_write(RAM, 1).is_none());
    assert!(core0.resolve_wasm_tlb_page(RAM, 1, false).is_none());
    assert!(core0.resolve_wasm_tlb_page(RAM, 1, true).is_none());
    // While private page 0 IS still cached/accessible.
    assert!(core0.fast_page_read(RAM, 0).is_some());
    assert!(core0.fast_page_write(RAM, 0).is_some());
    assert!(core0.resolve_wasm_tlb_page(RAM, 0, true).is_some());
    // And read_tlb / write_tlb hold no entry for shared PFN 1.
    let vpn1 = gndli_core::AlignedVpn::from_pfn(1);
    assert!(!core0.has_read_tlb_entry(RAM, vpn1, MmuMode::USER));
    assert!(!core0.has_write_tlb_entry(RAM, vpn1, MmuMode::USER));

    // SoftMmu::snapshot / restore / restore_dirty_report do NOT clobber SharedRamRegion.
    core0.begin_dirty_log();
    let snap0 = core0.snapshot();
    core0
        .write_bytes(Address::new(RAM, 0x0010), &[0x42])
        .expect("priv write");
    core1
        .write_bytes(Address::new(RAM, 0x8010), &[0x99])
        .expect("shared write");
    let rep = core0.restore_dirty_report(false);
    assert_eq!(rep.pages_restored, 1);
    let mut priv_b = [0u8; 1];
    core0
        .read_bytes(Address::new(RAM, 0x0010), &mut priv_b)
        .expect("priv read");
    assert_eq!(priv_b[0], 0);
    let mut sh_b = [0u8; 1];
    core0
        .read_bytes(Address::new(RAM, 0x1010), &mut sh_b)
        .expect("shared read");
    assert_eq!(sh_b[0], 0x99);
    core0.restore(&snap0);
    assert_eq!(core0.shared_ram_regions().len(), 1);
    core0
        .read_bytes(Address::new(RAM, 0x1010), &mut sh_b)
        .expect("shared after restore");
    assert_eq!(sh_b[0], 0x99);

    // Detach restores non-shared status.
    assert!(core0.detach_shared_ram(RAM, 0x1000).is_some());
    assert!(!core0.has_shared_ram());
}

#[test]
fn shared_ram_smc_epochs_dirty_log_and_snapshot_codec() {
    // 4 GiB sparse region must materialize zero pages and serialize compactly.
    let region = SharedRamRegion::new(4 * 1024 * 1024 * 1024);
    assert_eq!(region.materialized_page_count(), 0);
    let mut core0 = SoftMmu::new();
    let mut core1 = SoftMmu::new();
    core0
        .attach_shared_ram(RAM, 0x4000_0000, region.clone())
        .expect("attach 0");
    core1
        .attach_shared_ram(RAM, 0x4000_0000, region.clone())
        .expect("attach 1");
    assert!(!core1.has_shared_ram_smc_since());

    region
        .write_bytes(0x2000, &[0x90, 0x90, 0x90, 0xc3])
        .expect("w");
    let dv0 = region.data_version();
    let smc0 = region.smc_epoch();
    // Normal data write does not bump data_version or smc_epoch.
    region.write_bytes(0x3000, &[1, 2, 3, 4]).expect("w data");
    assert_eq!(region.data_version(), dv0);
    assert_eq!(region.smc_epoch(), smc0);

    // Digest masks IN_CODE_CACHE and watchpoints.
    let digest_before = region.content_digest();
    core0
        .mark_code_range(Address::new(RAM, 0x4000_2000), 4)
        .expect("mark code");
    region
        .set_watchpoint(0x3000, 4, true, false, true)
        .expect("watch");
    assert_eq!(region.content_digest(), digest_before);
    region
        .set_watchpoint(0x3000, 4, true, false, false)
        .expect("unwatch");

    // Idempotent write to code page does NOT bump smc_epoch.
    region.write_bytes(0x2000, &[0x90]).expect("idempotent");
    assert_eq!(region.smc_epoch(), smc0);

    // Non-idempotent write to code page bumps smc_epoch immediately for peer core.
    region.write_bytes(0x2000, &[0xcc]).expect("patch");
    assert_eq!(region.smc_epoch(), smc0 + 1);
    assert!(core1.has_shared_ram_smc_since());
    assert!(!core1.has_shared_ram_smc_since());

    // protect_range stripping EXEC bumps both data_version and smc_epoch.
    region
        .protect_range(0x2000, 4, PagePerm::RW | PagePerm::INIT)
        .expect("protect");
    assert_eq!(region.data_version(), dv0 + 1);
    assert_eq!(region.smc_epoch(), smc0 + 2);
    assert!(core1.has_shared_ram_smc_since());

    // Dirty log + restore_dirty_report.
    region.begin_dirty_log();
    region.write_bytes(0x5000, &[0xde, 0xad]).expect("dirty w");
    region.stop_dirty_log();
    region.write_bytes(0x6000, &[0xbe]).expect("unlogged w");
    let rep = region.restore_dirty_report(false);
    assert_eq!(rep.pages_restored, 1);
    let mut b5 = [0u8; 2];
    region.read_bytes(0x5000, &mut b5).expect("r5");
    assert_eq!(b5, [0, 0]);
    let mut b6 = [0u8; 1];
    region.read_bytes(0x6000, &mut b6).expect("r6");
    assert_eq!(b6, [0xbe]);

    // Deterministic snapshot serialization with zero-page skipping & BLAKE3 tamper detection.
    region.write_bytes(0x7000, &[0u8; 64]).expect("zero page");
    let snap = region.snapshot();
    let bytes1 = snap.to_bytes().expect("to_bytes 1");
    let bytes2 = snap.to_bytes().expect("to_bytes 2");
    assert_eq!(bytes1, bytes2);
    assert!(
        bytes1.len() < 64 * 1024,
        "4 GiB sparse snapshot must stay tiny"
    );

    let decoded = SharedRamSnapshot::from_bytes(&bytes1).expect("from_bytes");
    assert_eq!(decoded.content_digest(), region.content_digest());

    let mut tampered = bytes1.clone();
    tampered[20] ^= 1;
    assert!(SharedRamSnapshot::from_bytes(&tampered).is_err());

    // Restore into a mismatched-size region fails cleanly.
    let small = SharedRamRegion::new(4096);
    assert!(small.restore(&decoded).is_err());

    // Restore back into `region` restores prior bytes and bumps epochs.
    let region_copy = SharedRamRegion::new(4 * 1024 * 1024 * 1024);
    region_copy.restore(&decoded).expect("restore");
    assert_eq!(region_copy.content_digest(), region.content_digest());
}

#[test]
fn asan_lite_fast_filter_and_serde_roundtrip() {
    let mut mmu = SoftMmu::new();
    let mut asan = AsanLite::new(RAM, 0x10_0000, 0x10_0000, 16, 4);
    assert!(!asan.may_need_check(Address::new(RAM, 0x10_0000), 8));
    let ptr = asan.alloc(&mut mmu, 32, 16).expect("alloc");
    assert!(asan.may_need_check(Address::new(RAM, ptr - 8), 1));
    assert_eq!(
        asan.classify_fault(Address::new(RAM, ptr - 4))
            .map(|(k, _)| k),
        Some(SanitizerKind::AsanOutOfBounds)
    );
    assert_eq!(
        asan.classify_fault(Address::new(RAM, ptr + 32))
            .map(|(k, _)| k),
        Some(SanitizerKind::AsanOutOfBounds)
    );
    assert!(asan.classify_fault(Address::new(RAM, 0x50_0000)).is_none());

    // Free & check UAF.
    asan.free(&mut mmu, ptr, Address::new(RAM, 0x1000))
        .expect("free");
    assert_eq!(
        asan.classify_fault(Address::new(RAM, ptr + 4))
            .map(|(k, _)| k),
        Some(SanitizerKind::AsanUseAfterFree)
    );

    // Serde round-trip preserves zero false negatives (filter starts disabled/fail-closed).
    let raw = serde_json::to_string(&asan).expect("ser");
    let restored: AsanLite = serde_json::from_str(&raw).expect("de");
    assert!(!restored.fast_filter().is_enabled());
    assert_eq!(
        restored
            .classify_fault(Address::new(RAM, ptr + 4))
            .map(|(k, _)| k),
        Some(SanitizerKind::AsanUseAfterFree)
    );
    restored.rebuild_fast_filter();
    assert!(restored.fast_filter().is_enabled());
    assert_eq!(
        restored
            .classify_fault(Address::new(RAM, ptr + 4))
            .map(|(k, _)| k),
        Some(SanitizerKind::AsanUseAfterFree)
    );
}

#[test]
fn pac_userop_dispatch_qarma5_and_qarma3() {
    let mut state = PacState::default();
    state.keys.apia = PacKey::new(0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210);
    state.keys.apda = PacKey::new(0x1357_9bdf_2468_ace0, 0x0eca_8642_fdb9_7531);
    state.keys.apga = PacKey::new(0xaaaa_5555_1111_2222, 0x3333_4444_7777_8888);
    let ptr = 0x0000_0000_0040_0500u64;
    let sp = 0x0000_7fff_fffe_0000u64;

    for alg in [PacAlgorithm::Qarma5, PacAlgorithm::Qarma3] {
        state.config.algorithm = alg;
        let si = try_eval_pac_userop("pacia", ptr, sp, &state).expect("pacia");
        assert_eq!(si, pacia(ptr, sp, &state));
        assert_eq!(
            try_eval_pac_userop("AuthIA", si, sp, &state),
            Some(autia(si, sp, &state))
        );
        assert_eq!(
            try_eval_pac_userop("xpac", si, 0, &state),
            Some(xpaci(si, &state))
        );
        let sd = try_eval_pac_userop("pacda", ptr, sp, &state).expect("pacda");
        assert_eq!(sd, pacda(ptr, sp, &state));
        assert_eq!(
            try_eval_pac_userop("AuthDA", sd, sp, &state),
            Some(autda(sd, sp, &state))
        );
        assert_eq!(
            try_eval_pac_userop("xpac", sd, 1, &state),
            Some(xpacd(sd, &state))
        );
        assert_eq!(
            try_eval_pac_userop("pacga", ptr, sp, &state),
            Some(pacga(ptr, sp, &state))
        );
    }
    assert_eq!(try_eval_pac_userop("unknown_op", 0, 0, &state), None);
}

struct SharedPtTranslator {
    pt_pa: u64,
}

impl VaTranslator for SharedPtTranslator {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        _access: VaAccess,
        phys_read: PhysReadCallback<'_>,
        phys_write: PhysWriteCallback<'_>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let mut pte_bytes = [0u8; 8];
        phys_read(self.pt_pa, &mut pte_bytes)?;
        let pte = u64::from_le_bytes(pte_bytes);
        if (pte & 1) == 0 {
            return Err(MemFaultKind::Unmapped);
        }
        // Set A-bit (bit 1) in page table inside shared RAM on first walk.
        if (pte & 2) == 0 {
            phys_write(self.pt_pa, &(pte | 2).to_le_bytes())?;
        }
        let target_base = pte & !0xfff;
        Ok(VaTranslation {
            paddr: target_base | (vaddr & 0xfff),
            page_size: 4096,
            writable: true,
            executable: true,
        })
    }
}

#[test]
fn shared_ram_paging_unaligned_and_undo_rollback() {
    // 1. Page table + target page both live inside SharedRamRegion.
    let shared = SharedRamRegion::new(0x4000);
    // PT at PA 0x10_0000 maps any VA -> PA 0x10_2000.
    shared
        .write_bytes(0x0000, &(0x10_2000u64 | 1).to_le_bytes())
        .expect("write pte");
    shared
        .write_bytes(0x2010, &[0x5a, 0x6b])
        .expect("write data");

    let mut mmu = SoftMmu::new();
    mmu.attach_shared_ram(RAM, 0x10_0000, shared.clone())
        .expect("attach");
    mmu.set_translator(Some(Arc::new(SharedPtTranslator { pt_pa: 0x10_0000 })));
    assert!(mmu.paging_enabled());

    let mut out = [0u8; 2];
    mmu.read_bytes(Address::new(RAM, 0x5010), &mut out)
        .expect("paged read");
    assert_eq!(out, [0x5a, 0x6b]);
    // A-bit was flushed back into shared RAM page table.
    let mut pte_after = [0u8; 8];
    shared.read_bytes(0x0000, &mut pte_after).expect("read pte");
    assert_eq!(u64::from_le_bytes(pte_after) & 2, 2);

    // Paged VA mapping to shared PA must NEVER enter fast TLB or Wasm TLB.
    assert!(mmu.fast_page_read(RAM, 5).is_none());
    assert!(mmu.fast_page_write(RAM, 5).is_none());
    assert!(mmu.resolve_wasm_tlb_page(RAM, 5, false).is_none());
    assert!(mmu.resolve_wasm_tlb_page(RAM, 5, true).is_none());
    assert!(mmu.is_phys_page_exec(RAM, 0x102, true));

    // mark_code_range translates VA -> shared PA and tracks SMC on backing shared RAM.
    let smc0 = shared.smc_epoch();
    mmu.mark_code_range(Address::new(RAM, 0x5010), 2)
        .expect("mark code");
    shared.write_bytes(0x2010, &[0xff]).expect("patch");
    assert_eq!(shared.smc_epoch(), smc0 + 1);

    // Undo capture & restore works across shared RAM.
    let undo = mmu.capture_undo(Address::new(RAM, 0x5010), 2);
    mmu.write_bytes(Address::new(RAM, 0x5010), &[0x11, 0x22])
        .expect("overwrite");
    mmu.restore_undo(&undo);
    mmu.read_bytes(Address::new(RAM, 0x5010), &mut out)
        .expect("after undo");
    assert_eq!(out, [0xff, 0x6b]);

    // 2. Unaligned attachment [0x1800, 0x2800) blocks fast TLB for both page 1 and page 2.
    let mut mmu2 = SoftMmu::new();
    mmu2.map_range(
        Address::new(RAM, 0x1000),
        0x2000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map priv");
    mmu2.attach_shared_ram(RAM, 0x1800, SharedRamRegion::new(0x1000))
        .expect("attach unaligned");
    assert!(mmu2.fast_page_read(RAM, 1).is_none());
    assert!(mmu2.fast_page_read(RAM, 2).is_none());
    assert!(mmu2.fast_page_write(RAM, 1).is_none());
    assert!(mmu2.fast_page_write(RAM, 2).is_none());
    assert!(mmu2.resolve_wasm_tlb_page(RAM, 1, false).is_none());
    assert!(mmu2.resolve_wasm_tlb_page(RAM, 2, true).is_none());
}

#[test]
fn shared_ram_detach_epoch_never_collides() {
    let a = SharedRamRegion::new(0x4000);
    let b = SharedRamRegion::new(0x4000);
    let mut mmu = SoftMmu::new();

    mmu.attach_shared_ram(RAM, 0x1000, a.clone())
        .expect("attach A");
    a.mark_code_range(0, 4).expect("mark A");
    a.write_bytes(0, &[0x90]).expect("smc A -> 1");
    a.protect_range(0x1000, 0x1000, PagePerm::R | PagePerm::INIT)
        .expect("dv A -> 1");
    assert_eq!(a.smc_epoch(), 1);
    assert_eq!(a.data_version(), 1);

    mmu.attach_shared_ram(RAM, 0x8000, b).expect("attach B");
    let before = mmu.shared_ram_epochs();
    assert_eq!(before.data_version, 3);
    assert_eq!(before.smc_epoch, 3);

    let _detached = mmu.detach_shared_ram(RAM, 0x1000).expect("detach A");
    let after = mmu.shared_ram_epochs();
    assert_eq!(after.data_version, 4);
    assert_eq!(after.smc_epoch, 4);
    assert_ne!(after, before);

    // Clone preserves retired accumulators.
    let cloned = mmu.clone();
    assert_eq!(cloned.shared_ram_epochs(), after);

    // Re-attaching A keeps epochs strictly advancing.
    mmu.attach_shared_ram(RAM, 0x1000, a).expect("reattach A");
    let reattached = mmu.shared_ram_epochs();
    assert!(reattached.data_version > after.data_version);
    assert!(reattached.smc_epoch > after.smc_epoch);
}

#[test]
fn shared_ram_mark_on_fetch_and_restore_undo_smc() {
    let shared = SharedRamRegion::new(0x2000);
    shared.write_bytes(0x100, &[0x01, 0x02]).expect("init");
    let mut mmu = SoftMmu::new();
    mmu.attach_shared_ram(RAM, 0x4000, shared.clone())
        .expect("attach");

    // Atomic mark-on-fetch arms IN_CODE_CACHE without a separate mark_code_range call.
    assert!(!mmu.mark_shared_code_on_fetch());
    mmu.set_mark_shared_code_on_fetch(true);
    let mut insn = [0u8; 2];
    let n = mmu
        .fetch_bytes_mut(Address::new(RAM, 0x4100), &mut insn, true)
        .expect("fetch");
    assert_eq!(n, 2);
    assert_eq!(insn, [0x01, 0x02]);
    mmu.set_mark_shared_code_on_fetch(false);
    let smc0 = shared.smc_epoch();
    shared.write_bytes(0x100, &[0x03]).expect("peer write");
    assert_eq!(shared.smc_epoch(), smc0 + 1);

    // Undo capture before peer marks IN_CODE_CACHE: restore_undo must bump smc_epoch,
    // push smc_events, bump data_version when perm changes, and preserve IN_CODE_CACHE.
    shared.write_bytes(0x200, &[0xaa, 0xbb]).expect("init 2");
    let undo = mmu.capture_undo(Address::new(RAM, 0x4200), 2);
    shared.write_bytes(0x200, &[0xcc, 0xdd]).expect("overwrite");
    shared
        .protect_range(0x200, 2, PagePerm::RX | PagePerm::INIT)
        .expect("ro");
    shared.mark_code_range(0x200, 2).expect("peer mark code");
    let _drained = mmu.drain_smc_events();
    let smc_before = shared.smc_epoch();
    let dv_before = shared.data_version();

    mmu.restore_undo(&undo);
    let mut restored = [0u8; 2];
    shared.read_bytes(0x200, &mut restored).expect("read");
    assert_eq!(restored, [0xaa, 0xbb]);
    assert!(shared.smc_epoch() > smc_before);
    assert!(shared.data_version() > dv_before);
    assert!(!mmu.drain_smc_events().is_empty());

    // Subsequent write must still trigger SMC because IN_CODE_CACHE was preserved.
    let smc_after_undo = shared.smc_epoch();
    shared.write_bytes(0x200, &[0xee]).expect("post-undo write");
    assert_eq!(shared.smc_epoch(), smc_after_undo + 1);
}

#[test]
fn shared_ram_terabyte_has_any_mapped_and_full_protect() {
    let one_tib = 1u64 << 40;
    // with_perm strips host-only IN_CODE_CACHE.
    let stripped = SharedRamRegion::with_perm(4096, PagePerm::RWX | PagePerm::IN_CODE_CACHE);
    assert!(!stripped.default_perm().contains(PagePerm::IN_CODE_CACHE));

    let empty = SharedRamRegion::with_perm(one_tib, PagePerm::empty());
    assert!(!empty.has_any_mapped(0, one_tib));
    assert!(!empty.has_any_mapped(one_tib, 4096));
    assert!(!empty.has_any_mapped(one_tib + 100, u64::MAX));
    empty
        .map_range(one_tib - 0x2000, 0x1000, PagePerm::RW)
        .expect("map high page");
    assert!(!empty.has_any_mapped(0, one_tib - 0x2000));
    assert!(empty.has_any_mapped(0, one_tib));

    let mapped = SharedRamRegion::with_perm(one_tib, PagePerm::RWX | PagePerm::INIT);
    assert!(mapped.has_any_mapped(0, one_tib));
    mapped.write_bytes(0x1000, &[0x42]).expect("touch 1 page");
    mapped.mark_code_range(0x1000, 1).expect("mark code");
    let smc0 = mapped.smc_epoch();
    // Full-region protect_range on 1 TiB with 1 materialized page stays O(materialized pages).
    mapped
        .protect_range(0, one_tib, PagePerm::R | PagePerm::INIT)
        .expect("protect all");
    assert_eq!(mapped.smc_epoch(), smc0 + 1);
    assert!(mapped.write_bytes(0x1000, &[0x43]).is_err());
    assert!(mapped.write_bytes(one_tib - 16, &[0x01]).is_err());
}

#[test]
fn sanitizer_filter_panic_recovery_keeps_seqlock_parity() {
    use gndli_emu::{FilterSpan, SanitizerFastFilter};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let filter = SanitizerFastFilter::new();
    let res = catch_unwind(AssertUnwindSafe(|| {
        filter.rebuild_from((0..2).map(|i| -> FilterSpan {
            assert_eq!(i, 0, "simulated iterator panic");
            FilterSpan::new(0x1000, 64)
        }));
    }));
    assert!(res.is_err());
    // While poisoned mid-rebuild, seq stays odd and readers fail closed.
    assert_eq!(filter.rebuild_seq() & 1, 1);
    assert!(filter.may_need_check(0x9999_0000, 4));

    // Next rebuild restores even parity without inverting the seqlock.
    filter.rebuild_from([FilterSpan::new(0x2000, 64)]);
    assert_eq!(filter.rebuild_seq() & 1, 0);
    assert!(filter.may_need_check(0x2000, 4));
    assert!(!filter.may_need_check(0x9999_0000, 4));
}
