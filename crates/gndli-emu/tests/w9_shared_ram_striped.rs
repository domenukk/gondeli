// SPDX-License-Identifier: MIT OR Apache-2.0
//! Concurrent stress and coherence tests for the cache-line-striped [`SharedRamRegion`].

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use gndli_core::{Address, AddressSpaceId, Endianness, ShadowTagMode};
use gndli_emu::{
    AtomicShadowPlane, MemAccessFault, MemFaultKind, PagePerm, SharedRamRegion, SharedRamSnapshot,
    SoftMmu,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const REGION_SIZE: u64 = 16 * 1024 * 1024;
const PAGE_BASE: u64 = 0x1_0000;
const LINE_STRIDE: u64 = 64;
const PAGE_STRIDE: u64 = 4096;
const THREADS: usize = 4;

#[test]
fn striped_same_page_disjoint_lines_and_pages_no_lost_writes() {
    let region = SharedRamRegion::new(REGION_SIZE);
    let barrier = Arc::new(Barrier::new(THREADS));
    let iters: u64 = 20_000;
    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let r = region.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let line_off = PAGE_BASE + (tid as u64) * LINE_STRIDE;
            let page_off = PAGE_BASE * 2 + (tid as u64) * PAGE_STRIDE;
            let _wait = b.wait();
            for i in 1..=iters {
                let tag = ((tid as u64) << 48) | i;
                r.write_bytes(line_off, &tag.to_le_bytes())
                    .expect("line write");
                r.write_bytes(page_off, &tag.to_le_bytes())
                    .expect("page write");
                if (i & 0x3ff) == 0 {
                    let mut buf = [0u8; 8];
                    r.read_bytes(line_off, &mut buf).expect("line read");
                    assert_eq!(u64::from_le_bytes(buf), tag);
                    r.read_bytes(page_off, &mut buf).expect("page read");
                    assert_eq!(u64::from_le_bytes(buf), tag);
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker joined");
    }
    for tid in 0..THREADS {
        let expected = ((tid as u64) << 48) | iters;
        let mut buf = [0u8; 8];
        region
            .read_bytes(PAGE_BASE + (tid as u64) * LINE_STRIDE, &mut buf)
            .expect("final line read");
        assert_eq!(u64::from_le_bytes(buf), expected);
        region
            .read_bytes(PAGE_BASE * 2 + (tid as u64) * PAGE_STRIDE, &mut buf)
            .expect("final page read");
        assert_eq!(u64::from_le_bytes(buf), expected);
    }
    assert_eq!(region.materialized_page_count(), 1 + THREADS);
}

#[test]
fn striped_subword_same_u64_disjoint_lanes_are_atomic() {
    let region = SharedRamRegion::new(REGION_SIZE);
    region.write_bytes(PAGE_BASE, &[0u8; 8]).expect("seed");
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for tid in 0..THREADS {
        let r = region.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let off = PAGE_BASE + (tid as u64) * 2;
            let _wait = b.wait();
            for step in 1u16..=5_000 {
                let val = ((tid as u16) << 13) | (step & 0x1fff);
                r.write_bytes(off, &val.to_le_bytes()).expect("u16 write");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker joined");
    }
    for tid in 0..THREADS {
        let mut buf = [0u8; 2];
        region
            .read_bytes(PAGE_BASE + (tid as u64) * 2, &mut buf)
            .expect("u16 read");
        let expected = ((tid as u16) << 13) | (5_000u16 & 0x1fff);
        assert_eq!(u16::from_le_bytes(buf), expected);
    }
}

#[test]
fn striped_unaligned_and_cross_line_cas_and_rw() {
    let region = SharedRamRegion::new(REGION_SIZE);
    // Warm the page.
    region.write_bytes(PAGE_BASE, &[0u8; 16]).expect("warm");

    // Multi-word within one 64-byte line (16 bytes at offset 4..20).
    let pat16: [u8; 16] = core::array::from_fn(|i| (i as u8).wrapping_mul(17) ^ 0x5a);
    region.write_bytes(PAGE_BASE + 4, &pat16).expect("w16");
    let mut got16 = [0u8; 16];
    region.read_bytes(PAGE_BASE + 4, &mut got16).expect("r16");
    assert_eq!(got16, pat16);

    // Cross-64-byte-line read/write (offset 56..88).
    let pat32: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_add(0x80));
    region.write_bytes(PAGE_BASE + 56, &pat32).expect("w32");
    let mut got32 = [0u8; 32];
    region.read_bytes(PAGE_BASE + 56, &mut got32).expect("r32");
    assert_eq!(got32, pat32);

    // Cross-word unaligned u64 CAS (offset 62 crosses both u64 and 64-byte line).
    let cross_off = PAGE_BASE + 126;
    region
        .write_bytes(cross_off, &0u64.to_le_bytes())
        .expect("seed cross");
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let r = region.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let _wait = b.wait();
            for _ in 0..200 {
                loop {
                    let mut raw = [0u8; 8];
                    r.read_bytes(cross_off, &mut raw).expect("read");
                    let cur = u64::from_le_bytes(raw);
                    let res = r
                        .compare_exchange_u64(cross_off, cur, cur + 1, Endianness::Little)
                        .expect("cas cross");
                    if res.succeeded {
                        break;
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("join");
    }
    let mut final_raw = [0u8; 8];
    region.read_bytes(cross_off, &mut final_raw).expect("final");
    assert_eq!(u64::from_le_bytes(final_raw), (THREADS as u64) * 200);

    // Unaligned u32 CAS in big-endian crossing a u64 boundary (offset 6..10).
    let u32_off = PAGE_BASE + 256 + 6;
    let first = region
        .compare_exchange_u32(u32_off, 0, 0x0102_0304, Endianness::Big)
        .expect("cas32 unaligned");
    assert!(first.succeeded);
    let mut be = [0u8; 4];
    region.read_bytes(u32_off, &mut be).expect("read be");
    assert_eq!(be, [1, 2, 3, 4]);
}

#[test]
fn striped_snapshot_cow_and_cross_region_restore_isolation() {
    let r1 = SharedRamRegion::new(REGION_SIZE);
    // Warm gate cache with fast-writable writes.
    for i in 0u64..8 {
        r1.write_bytes(PAGE_BASE + i * LINE_STRIDE, &(100 + i).to_le_bytes())
            .expect("seed");
    }
    let snap = r1.snapshot();
    let snap_digest = snap.content_digest();
    let snap_wire = snap.to_bytes().expect("to_bytes");

    // Mutate r1 aggressively across all lines after snapshot; snapshot must remain untouched.
    for i in 0u64..8 {
        r1.write_bytes(PAGE_BASE + i * LINE_STRIDE, &(999 + i).to_le_bytes())
            .expect("mutate");
    }
    assert_eq!(snap.content_digest(), snap_digest);
    assert_ne!(r1.content_digest(), snap_digest);

    // Restore snap into a fresh region (write_gen == 1), mutate r2, confirm snap stays frozen.
    let r2 = SharedRamRegion::new(REGION_SIZE);
    r2.restore(&snap).expect("restore r2");
    assert_eq!(r2.content_digest(), snap_digest);
    r2.write_bytes(PAGE_BASE, &0xdead_beefu64.to_le_bytes())
        .expect("mutate r2");
    assert_eq!(snap.content_digest(), snap_digest);

    // Restore again from snap and from decoded wire bytes.
    r2.restore(&snap).expect("restore r2 again");
    assert_eq!(r2.content_digest(), snap_digest);
    let decoded = SharedRamSnapshot::from_bytes(&snap_wire).expect("from_bytes");
    r1.restore(&decoded).expect("restore r1");
    assert_eq!(r1.content_digest(), snap_digest);
}

#[test]
fn striped_dirty_log_invalidates_warm_fast_write_gates() {
    let region = SharedRamRegion::new(REGION_SIZE);
    region
        .write_bytes(PAGE_BASE, &0x1111u64.to_le_bytes())
        .expect("seed");
    region
        .write_bytes(PAGE_BASE, &0x2222u64.to_le_bytes())
        .expect("warm");

    region.begin_dirty_log();
    region
        .write_bytes(PAGE_BASE, &0x3333u64.to_le_bytes())
        .expect("dirty 1");
    region
        .write_bytes(PAGE_BASE, &0x4444u64.to_le_bytes())
        .expect("dirty 2");
    let rep1 = region.restore_dirty_report(true);
    assert_eq!(rep1.pages_restored, 1);
    let mut buf = [0u8; 8];
    region.read_bytes(PAGE_BASE, &mut buf).expect("read 1");
    assert_eq!(u64::from_le_bytes(buf), 0x2222);

    // Second round with keep_active=true must still record cleanly.
    region
        .write_bytes(PAGE_BASE, &0x5555u64.to_le_bytes())
        .expect("dirty 3");
    let rep2 = region.restore_dirty_report(false);
    assert_eq!(rep2.pages_restored, 1);
    region.read_bytes(PAGE_BASE, &mut buf).expect("read 2");
    assert_eq!(u64::from_le_bytes(buf), 0x2222);
}

#[test]
fn striped_concurrent_smc_and_protect_invalidate_gate_cache() {
    let region = SharedRamRegion::new(REGION_SIZE);
    region
        .write_bytes(PAGE_BASE, &0x9090_9090u32.to_le_bytes())
        .expect("seed");
    // Warm gate cache as fast_writable before marking code.
    region
        .write_bytes(PAGE_BASE, &0x9090_9090u32.to_le_bytes())
        .expect("warm");
    let stop = Arc::new(AtomicBool::new(false));
    let start = Arc::new(Barrier::new(2));
    let writes = Arc::new(AtomicU64::new(0));
    let r_w = region.clone();
    let s_w = Arc::clone(&stop);
    let b_w = Arc::clone(&start);
    let w_cnt = Arc::clone(&writes);
    let writer = thread::spawn(move || {
        // Warm the writer's fast-write path before signaling readiness so we specifically test
        // invalidation of a hot write gate once `fetch_bytes` marks the page as code.
        let _warm = r_w.write_bytes(PAGE_BASE, &0x9090_9090u32.to_le_bytes());
        let _ready = b_w.wait();
        let mut v: u32 = 1;
        while !s_w.load(Ordering::Relaxed) {
            let _res = r_w.write_bytes(PAGE_BASE, &v.to_le_bytes());
            w_cnt.fetch_add(1, Ordering::Release);
            v = v.wrapping_add(1);
            if (v & 0xff) == 0 {
                thread::yield_now();
            }
        }
    });
    let mut mmu = SoftMmu::new();
    mmu.attach_shared_ram(RAM, 0x8000_0000, region.clone())
        .expect("attach");
    assert!(mmu.is_unpaged_shared_page(RAM, 0x8000_0000 >> 12));
    assert!(!mmu.is_unpaged_shared_page(RAM, 0x1000 >> 12));
    mmu.set_mark_shared_code_on_fetch(true);
    let _ready = start.wait();

    // Capture the baseline epoch before the initial fetch marks `PAGE_BASE` as code, then wait
    // with brief sleep backoff so busy 2-vCPU CI runners always schedule the writer after marking.
    let epoch_before = region.smc_epoch();
    let mut insn = [0u8; 4];
    let n0 = mmu
        .fetch_bytes(Address::new(RAM, 0x8000_0000 + PAGE_BASE), &mut insn, true)
        .expect("initial fetch");
    assert_eq!(n0, 4);
    let writes_after_mark = writes.load(Ordering::Acquire);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut saw_smc = region.smc_epoch() != epoch_before || mmu.has_shared_ram_smc_since();
    let mut spins = 0u32;
    while !saw_smc && Instant::now() < deadline {
        let n = mmu
            .fetch_bytes(Address::new(RAM, 0x8000_0000 + PAGE_BASE), &mut insn, true)
            .expect("fetch");
        assert_eq!(n, 4);
        if region.smc_epoch() != epoch_before || mmu.has_shared_ram_smc_since() {
            saw_smc = true;
            break;
        }
        spins = spins.saturating_add(1);
        if spins <= 64 {
            thread::yield_now();
        } else {
            thread::sleep(Duration::from_millis(1));
        }
    }
    let final_writes = writes.load(Ordering::Acquire);
    stop.store(true, Ordering::Relaxed);
    writer.join().expect("writer join");
    assert!(
        saw_smc,
        "expected concurrent writer to bump smc_epoch (writes_after_mark={writes_after_mark}, final_writes={final_writes})"
    );

    // Strip WRITE permission and confirm warm gate immediately rejects writes.
    region
        .protect_range(PAGE_BASE, 4096, PagePerm::R | PagePerm::INIT)
        .expect("protect ro");
    assert_eq!(
        region.write_bytes(PAGE_BASE, &[1, 2, 3, 4]),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, PAGE_BASE),
            kind: MemFaultKind::NoWrite,
        })
    );
}

#[test]
fn striped_non_init_region_tracks_init_bits_and_snapshot_wire_parity() {
    let region = SharedRamRegion::with_perm(REGION_SIZE, PagePerm::RW);
    region
        .write_bytes(PAGE_BASE, &0x1234_5678u32.to_le_bytes())
        .expect("write");
    let mut mmu = SoftMmu::new();
    mmu.set_check_uninit(true);
    mmu.attach_shared_ram(RAM, 0x4000_0000, region.clone())
        .expect("attach");
    let mut ok_buf = [0u8; 4];
    mmu.read_bytes(Address::new(RAM, 0x4000_0000 + PAGE_BASE), &mut ok_buf)
        .expect("init read");
    assert_eq!(u32::from_le_bytes(ok_buf), 0x1234_5678);
    let mut bad_buf = [0u8; 4];
    assert_eq!(
        mmu.read_bytes(Address::new(RAM, 0x4000_0000 + PAGE_BASE + 4), &mut bad_buf),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, 0x4000_0000 + PAGE_BASE + 4),
            kind: MemFaultKind::Uninitialized,
        })
    );
    let snap = region.snapshot();
    let wire = snap.to_bytes().expect("wire");
    assert_eq!(&wire[..8], b"GNDLISRM");
    let decoded = SharedRamSnapshot::from_bytes(&wire).expect("decode");
    assert_eq!(decoded.content_digest(), region.content_digest());
}

#[test]
fn striped_unlogged_code_mark_or_clear_never_bypasses_dirty_log() {
    // 1. Existing page: mark_code -> begin_dirty_log -> clear_code_range -> fast write & CAS.
    let r = SharedRamRegion::new(REGION_SIZE);
    r.write_bytes(0, b"AAAA0000").expect("seed 0");
    r.write_bytes(PAGE_STRIDE, b"CCCC0000").expect("seed 1");
    r.write_bytes(PAGE_STRIDE * 2, b"EEEE0000").expect("seed 2");
    r.mark_code_range(0, 8).expect("mark 0");
    r.mark_code_range(PAGE_STRIDE, 8).expect("mark 1");
    r.mark_code_range(PAGE_STRIDE * 2, 8).expect("mark 2");
    r.begin_dirty_log();
    r.clear_code_range(0, 8).expect("clear 0");
    r.clear_all_code_bits();
    r.write_bytes(0, b"BBBB").expect("overwrite 0");
    r.write_bytes_raw(PAGE_STRIDE, b"DDDD")
        .expect("raw overwrite 1");
    let exp = u64::from_le_bytes(*b"EEEE0000");
    let cas = r
        .compare_exchange_u64(
            PAGE_STRIDE * 2,
            exp,
            u64::from_le_bytes(*b"FFFF0000"),
            Endianness::Little,
        )
        .expect("cas 2");
    assert!(cas.succeeded);
    let rep = r.restore_dirty_report(true);
    assert_eq!(rep.pages_restored, 3);
    let mut b = [0u8; 8];
    r.read_bytes(0, &mut b).expect("r0");
    assert_eq!(&b, b"AAAA0000");
    r.read_bytes(PAGE_STRIDE, &mut b).expect("r1");
    assert_eq!(&b, b"CCCC0000");
    r.read_bytes(PAGE_STRIDE * 2, &mut b).expect("r2");
    assert_eq!(&b, b"EEEE0000");

    // 2. Fresh unmaterialized page: begin_dirty_log -> mark_code -> clear_code -> write.
    let fresh = PAGE_STRIDE * 5;
    r.mark_code_range(fresh, 8).expect("mark fresh");
    r.clear_code_range(fresh, 8).expect("clear fresh");
    r.write_bytes(fresh, b"ZZZZ").expect("write fresh");
    let rep2 = r.restore_dirty_report(false);
    assert_eq!(rep2.pages_restored, 1);
    r.read_bytes(fresh, &mut b).expect("rfresh");
    assert_eq!(&b, &[0u8; 8]);
}

#[test]
fn striped_partial_single_line_fetch_copies_valid_prefix() {
    let region = SharedRamRegion::new(REGION_SIZE);
    let base = 0x8000_0000u64;
    // RX -> RW boundary within a single 64-byte cache line.
    region
        .write_bytes(PAGE_BASE, &[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88])
        .expect("seed rx->rw");
    region
        .protect_range(PAGE_BASE, 4, PagePerm::RX | PagePerm::INIT)
        .expect("rx");
    region
        .protect_range(PAGE_BASE + 4, 4, PagePerm::RW | PagePerm::INIT)
        .expect("rw");

    // RX -> unmapped boundary within a single 64-byte cache line.
    let unmap_off = PAGE_BASE + LINE_STRIDE;
    region
        .write_bytes(unmap_off, &[0xde, 0xad, 0xbe, 0xef, 0x99, 0x88, 0x77, 0x66])
        .expect("seed rx->unmap");
    region
        .protect_range(unmap_off, 4, PagePerm::RX | PagePerm::INIT)
        .expect("rx2");
    region.unmap_range(unmap_off + 4, 4).expect("unmap2");

    let mut mmu = SoftMmu::new();
    mmu.attach_shared_ram(RAM, base, region.clone())
        .expect("attach");
    for mark_code in [false, true] {
        mmu.set_mark_shared_code_on_fetch(mark_code);
        if mark_code {
            region.mark_code_range(PAGE_BASE, 4).expect("premark 1");
            region.mark_code_range(unmap_off, 4).expect("premark 2");
        }
        // Call twice so both cache-miss refill and warm-gate read paths are exercised.
        for _ in 0..2 {
            let mut buf1 = [0xaau8; 8];
            let n1 = mmu
                .fetch_bytes(Address::new(RAM, base + PAGE_BASE), &mut buf1, true)
                .expect("fetch rx->rw");
            assert_eq!(n1, 4);
            assert_eq!(&buf1[..4], &[0x11, 0x22, 0x33, 0x44]);

            let mut buf2 = [0xaau8; 8];
            let n2 = mmu
                .fetch_bytes(Address::new(RAM, base + unmap_off), &mut buf2, true)
                .expect("fetch rx->unmap");
            assert_eq!(n2, 4);
            assert_eq!(&buf2[..4], &[0xde, 0xad, 0xbe, 0xef]);
        }
    }

    // map_range strips host-only IN_CODE_CACHE so default_perm never carries stale code bits.
    let r2 = SharedRamRegion::new(PAGE_STRIDE);
    r2.map_range(0, PAGE_STRIDE, PagePerm::RWX | PagePerm::IN_CODE_CACHE)
        .expect("map strips code bit");
    assert!(!r2.default_perm().contains(PagePerm::IN_CODE_CACHE));
    r2.clear_code_range(0, PAGE_STRIDE).expect("clear noop");
}

#[test]
fn non_zero_mapped_pfns_skips_canonical_zero_pages_and_keeps_modified() {
    let mut mmu = SoftMmu::new();
    assert!(mmu.non_zero_mapped_pfns_in_space(RAM).is_empty());

    // Map 256 MiB across 64 L1 chunks with canonical zero pages (two distinct perm masks).
    let mib = 1024 * 1024u64;
    mmu.map_range(
        Address::new(RAM, 0),
        128 * mib,
        PagePerm::RWX | PagePerm::INIT,
    )
    .expect("map 128 MiB");
    mmu.map_range(
        Address::new(RAM, 128 * mib),
        128 * mib,
        PagePerm::R | PagePerm::INIT,
    )
    .expect("map 128 MiB ro");
    assert_eq!(mmu.mapped_pfns_in_space(RAM).len(), 65_536);
    assert!(mmu.non_zero_mapped_pfns_in_space(RAM).is_empty());

    // Non-zero write, all-zero write, and post-map protect_range across distinct L1 chunks.
    let pfn_nonzero = (50 * mib) >> 12;
    let pfn_written_zero = 3u64;
    let pfn_protected = (200 * mib) >> 12;
    let pfn_unmapped = (10 * mib) >> 12;
    mmu.write_bytes(Address::new(RAM, pfn_nonzero << 12), &[0x42])
        .expect("write nonzero");
    mmu.write_bytes(Address::new(RAM, pfn_written_zero << 12), &[0u8; 8])
        .expect("write zero");
    mmu.protect_range(
        Address::new(RAM, pfn_protected << 12),
        PAGE_STRIDE,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("protect");
    mmu.write_bytes(Address::new(RAM, pfn_unmapped << 12), &[0x99])
        .expect("write then unmap");
    mmu.unmap_range(Address::new(RAM, pfn_unmapped << 12), PAGE_STRIDE)
        .expect("unmap");
    // Full-page unmap drops the radix slot completely, leaving only written/protected PFNs.
    let got = mmu.non_zero_mapped_pfns_in_space(RAM);
    assert_eq!(got, vec![pfn_written_zero, pfn_nonzero, pfn_protected]);

    // Restoring a snapshot from a second SoftMmu conservatively retains its distinct zero Arc.
    let mut other = SoftMmu::new();
    other
        .map_range(
            Address::new(RAM, 0),
            PAGE_STRIDE,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map other");
    let snap = other.snapshot();
    mmu.restore(&snap);
    assert_eq!(mmu.non_zero_mapped_pfns_in_space(RAM), vec![0]);
}

#[test]
fn striped_compare_exchange_u128_concurrent_straddle_watch_and_dirty_log() {
    let region = SharedRamRegion::new(REGION_SIZE);
    // Warm same-line, 64 B straddle, gate-wrap straddle (line 47->48 in page 0x10 -> gates 63->0),
    // and 4 KiB page-boundary straddle offsets.
    let offsets = [
        PAGE_BASE,
        PAGE_BASE + 56,
        PAGE_BASE + 47 * LINE_STRIDE + 56,
        PAGE_BASE + PAGE_STRIDE - 8,
    ];
    for &off in &offsets {
        region.write_bytes(off, &[0u8; 16]).expect("warm");
        let init = u128::from(u64::MAX) << 64;
        let res = region
            .compare_exchange_u128(off, 0, init, Endianness::Little)
            .expect("seed cas128");
        assert!(res.succeeded);
    }

    // 4 writers increment low 64 bits and maintain hi == !lo; 1 reader asserts zero tearing.
    let iters = 150u64;
    let stop = Arc::new(AtomicBool::new(false));
    let r_read = region.clone();
    let s_read = Arc::clone(&stop);
    let reader = thread::spawn(move || {
        while !s_read.load(Ordering::Relaxed) {
            for &off in &offsets {
                let mut raw = [0u8; 16];
                r_read.read_bytes(off, &mut raw).expect("read128");
                let v = u128::from_le_bytes(raw);
                let lo = v as u64;
                let hi = (v >> 64) as u64;
                // Only assert atomicity on single-line and cross-page offsets (cross-line read
                // uses lock_consistent_read, single-line uses gate.read() exclusive with CAS write).
                assert_eq!(
                    hi, !lo,
                    "torn u128 observed at {off:#x}: lo={lo:#x} hi={hi:#x}"
                );
            }
        }
    });
    let barrier = Arc::new(Barrier::new(THREADS));
    let mut handles = Vec::with_capacity(THREADS);
    for _ in 0..THREADS {
        let r = region.clone();
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let _wait = b.wait();
            for &off in &offsets {
                for _ in 0..iters {
                    loop {
                        let mut raw = [0u8; 16];
                        r.read_bytes(off, &mut raw).expect("read");
                        let cur = u128::from_le_bytes(raw);
                        let lo = (cur as u64).wrapping_add(1);
                        let next = u128::from(lo) | (u128::from(!lo) << 64);
                        let res = r
                            .compare_exchange_u128(off, cur, next, Endianness::Little)
                            .expect("cas128");
                        if res.succeeded {
                            break;
                        }
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("writer");
    }
    stop.store(true, Ordering::Relaxed);
    reader.join().expect("reader");
    let expected_lo = (THREADS as u64) * iters;
    let expected = u128::from(expected_lo) | (u128::from(!expected_lo) << 64);
    for &off in &offsets {
        let mut raw = [0u8; 16];
        region.read_bytes(off, &mut raw).expect("final");
        assert_eq!(u128::from_le_bytes(raw), expected);
    }

    // Big-endian roundtrip & mismatch.
    let be_off = PAGE_BASE * 4;
    let val = 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128;
    let ok = region
        .compare_exchange_u128(be_off, 0, val, Endianness::Big)
        .expect("be cas");
    assert!(ok.succeeded);
    let miss = region
        .compare_exchange_u128(be_off, 0, 1, Endianness::Big)
        .expect("be miss");
    assert!(!miss.succeeded);
    assert_eq!(miss.previous, val);

    // Watchpoints (on final byte of a straddling 16-byte span), permissions, bounds, and overflow.
    let wp_off = PAGE_BASE * 5 + 56;
    region.write_bytes(wp_off, &[0u8; 16]).expect("warm wp");
    region
        .set_watchpoint(wp_off + 15, 1, false, true, true)
        .expect("set wwp");
    assert_eq!(
        region.compare_exchange_u128(wp_off, 99, 100, Endianness::Little),
        Err(MemAccessFault::Watchpoint {
            addr: Address::new(RAM, wp_off + 15),
            is_write: true,
        })
    );
    region
        .set_watchpoint(wp_off + 15, 1, false, true, false)
        .expect("clear wwp");
    region
        .set_watchpoint(wp_off + 15, 1, true, false, true)
        .expect("set rwp");
    assert_eq!(
        region.compare_exchange_u128(wp_off, 0, 1, Endianness::Little),
        Err(MemAccessFault::Watchpoint {
            addr: Address::new(RAM, wp_off + 15),
            is_write: false,
        })
    );
    region
        .set_watchpoint(wp_off + 15, 1, true, false, false)
        .expect("clear rwp");
    // Read-only and write-only pages fail cleanly with NoWrite / NoRead.
    region
        .protect_range(wp_off, 16, PagePerm::R | PagePerm::INIT)
        .expect("ro");
    assert_eq!(
        region.compare_exchange_u128(wp_off, 0, 1, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, wp_off),
            kind: MemFaultKind::NoWrite,
        })
    );
    region
        .protect_range(wp_off, 16, PagePerm::WRITE | PagePerm::INIT)
        .expect("wo");
    assert_eq!(
        region.compare_exchange_u128(wp_off, 0, 1, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, wp_off),
            kind: MemFaultKind::NoRead,
        })
    );
    assert!(matches!(
        region.compare_exchange_u128(REGION_SIZE - 8, 0, 1, Endianness::Little),
        Err(MemAccessFault::Fault {
            kind: MemFaultKind::Unmapped,
            ..
        })
    ));
    assert!(matches!(
        region.compare_exchange_u128(u64::MAX - 8, 0, 1, Endianness::Little),
        Err(MemAccessFault::Fault {
            kind: MemFaultKind::AddressOverflow,
            ..
        })
    ));

    // SMC epoch tracking & dirty-log interaction (including unlogged mark/clear).
    let smc_off = PAGE_BASE * 6 + 56;
    region.write_bytes(smc_off, &[0u8; 16]).expect("warm smc");
    region.mark_code_range(smc_off, 16).expect("mark");
    let ep0 = region.smc_epoch();
    let _idem = region
        .compare_exchange_u128(smc_off, 0, 0, Endianness::Little)
        .expect("idem");
    assert_eq!(region.smc_epoch(), ep0);
    let _chg = region
        .compare_exchange_u128(smc_off, 0, 123, Endianness::Little)
        .expect("chg");
    assert_eq!(region.smc_epoch(), ep0 + 1);
    region.begin_dirty_log();
    region.clear_code_range(smc_off, 16).expect("clear");
    let _dirty = region
        .compare_exchange_u128(smc_off, 123, 456, Endianness::Little)
        .expect("dirty cas");
    let rep = region.restore_dirty_report(false);
    assert_eq!(rep.pages_restored, 1);
    let mut restored = [0u8; 16];
    region.read_bytes(smc_off, &mut restored).expect("restored");
    assert_eq!(u128::from_le_bytes(restored), 123);
}

#[test]
fn atomic_shadow_plane_striped_concurrent_rw_and_deterministic_snapshot() {
    let off_plane = AtomicShadowPlane::new(ShadowTagMode::Off);
    assert_eq!(off_plane.allocated_chunks(), 0);
    assert_eq!(off_plane.allocated_pages(), 0);

    for mode in [ShadowTagMode::BitExact, ShadowTagMode::LabelU32] {
        let plane = Arc::new(AtomicShadowPlane::new(mode));
        assert_eq!(plane.allocated_chunks(), 0);
        let chunk_stride = 4 * 1024 * 1024u64;
        let barrier = Arc::new(Barrier::new(THREADS + 1));
        let mut handles = Vec::with_capacity(THREADS + 1);
        for tid in 0..THREADS {
            let p = Arc::clone(&plane);
            let b = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let _wait = b.wait();
                for c in 0..4u64 {
                    let chunk_idx = (tid as u64) * 4 + c;
                    let addr = chunk_idx * chunk_stride + (c * 13);
                    let tag = if mode == ShadowTagMode::BitExact {
                        1
                    } else {
                        (chunk_idx as u32) + 100
                    };
                    p.store(addr, tag);
                }
            }));
        }
        let p_snap = Arc::clone(&plane);
        let b_snap = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let _wait = b_snap.wait();
            for _ in 0..20 {
                let _n = p_snap.allocated_chunks();
                let _s = p_snap.snapshot();
            }
        }));
        for h in handles {
            h.join().expect("shadow thread");
        }
        assert_eq!(plane.allocated_chunks(), THREADS * 4);
        assert_eq!(plane.allocated_pages(), (THREADS * 4) as u64);
        let snap1 = plane.snapshot();
        let snap2 = plane.snapshot();
        assert_eq!(snap1, snap2);
        assert_eq!(snap1.pages.len(), THREADS * 4);

        let mut restored = AtomicShadowPlane::new(ShadowTagMode::Off);
        restored.restore(&snap1).expect("restore");
        assert_eq!(restored.snapshot(), snap1);
        for idx in 0..(THREADS * 4) as u64 {
            let addr = idx * chunk_stride + ((idx % 4) * 13);
            let expected = if mode == ShadowTagMode::BitExact {
                1
            } else {
                (idx as u32) + 100
            };
            assert_eq!(restored.load(addr), expected);
        }
        restored.clear();
        assert_eq!(restored.allocated_chunks(), 0);
        assert_eq!(restored.allocated_pages(), 0);
    }
}

#[test]
fn shared_ram_try_lock_direct_tlb_epoch_and_transient_watchpoint() {
    let region = SharedRamRegion::new(REGION_SIZE);
    let e0 = region.tlb_epoch();
    let dv0 = region.data_version();

    // First write materializes page -> bumps tlb_epoch, keeps data_version unchanged.
    region
        .write_bytes(PAGE_BASE, &[0x11, 0x22, 0x33, 0x44])
        .expect("mat");
    let e1 = region.tlb_epoch();
    assert!(e1 > e0, "page materialization must bump tlb_epoch");
    assert_eq!(
        region.data_version(),
        dv0,
        "normal write must not bump data_version"
    );

    // Subsequent single-word and multi-line in-place writes keep tlb_epoch stable.
    region
        .write_bytes(PAGE_BASE + 4, &[0x55, 0x66, 0x77, 0x88])
        .expect("fast wr");
    region
        .write_bytes(PAGE_BASE + 60, &[0xaa; 16])
        .expect("cross-line in-place wr");
    assert_eq!(
        region.tlb_epoch(),
        e1,
        "warm in-place writes must not bump tlb_epoch"
    );
    assert_eq!(region.data_version(), dv0);

    // Non-blocking direct guard succeeds when uncontended and fails immediately when contended.
    {
        let guard = region.try_lock_direct().expect("uncontended direct lock");
        assert_eq!(guard.tlb_epoch(), e1);
        let page = guard.page_ptr(PAGE_BASE, false).expect("materialized page");
        assert!(page.readable && page.writable);
        assert!(
            region.try_lock_direct().is_none(),
            "second concurrent try_lock_direct must fail non-blockingly"
        );
    }

    // Snapshot freezes pages -> bumps tlb_epoch (invalidating writable TLBs) without bumping data_version.
    let snap = region.snapshot();
    let e2 = region.tlb_epoch();
    assert!(e2 > e1, "snapshot must bump tlb_epoch");
    assert_eq!(
        region.data_version(),
        dv0,
        "snapshot must not bump data_version"
    );
    {
        let guard = region.try_lock_direct().expect("post-snap lock");
        let page = guard.page_ptr(PAGE_BASE, false).expect("frozen page");
        assert!(
            page.readable && !page.writable,
            "frozen CoW page must not be direct-writable"
        );
    }

    // Post-snapshot CoW write clones the page -> bumps tlb_epoch.
    region.write_bytes(PAGE_BASE, &[0x99]).expect("cow wr");
    let e3 = region.tlb_epoch();
    assert!(e3 > e2, "CoW clone must bump tlb_epoch");

    // Watchpoints, dirty-log toggles, code marks, protect, and restore all bump tlb_epoch.
    region
        .set_watchpoint(PAGE_BASE, 4, false, true, true)
        .expect("set wp");
    let e4 = region.tlb_epoch();
    assert!(e4 > e3);
    region
        .set_watchpoint(PAGE_BASE, 4, false, true, false)
        .expect("clr wp");
    let e5 = region.tlb_epoch();
    assert!(e5 > e4);
    region.begin_dirty_log();
    let e6 = region.tlb_epoch();
    assert!(e6 > e5);
    region.stop_dirty_log();
    let e7 = region.tlb_epoch();
    assert!(e7 > e6);
    region.mark_code_range(PAGE_BASE, 4).expect("mark code");
    let e8 = region.tlb_epoch();
    assert!(e8 > e7);
    region.restore(&snap).expect("restore");
    assert!(region.tlb_epoch() > e8);

    // SoftMmu::set_watchpoint_transient returns Ok(false) on un-watched pages and Ok(true) on
    // watchpoint-backed pages without bumping `data_tlb_epoch()`.
    let mut mmu = SoftMmu::new();
    let addr = Address::new(RAM, 0x8000);
    mmu.map_range(addr, PAGE_STRIDE, PagePerm::RW | PagePerm::INIT)
        .expect("map");
    assert!(
        !mmu.set_watchpoint_transient(addr, 4, true, true, true)
            .expect("unwatched transient")
    );
    mmu.set_watchpoint(addr, 4, true, true, true)
        .expect("arm watchpoint");
    let ep_wp = mmu.data_tlb_epoch();
    assert!(
        mmu.set_watchpoint_transient(addr, 4, true, true, false)
            .expect("disarm transient")
    );
    assert_eq!(mmu.data_tlb_epoch(), ep_wp);
    let mut buf = [0u8; 4];
    mmu.read_bytes(addr, &mut buf).expect("read after disarm");
    assert_eq!(buf, [0u8; 4]);
    assert!(
        mmu.set_watchpoint_transient(addr, 4, true, true, true)
            .expect("rearm transient")
    );
    assert_eq!(mmu.data_tlb_epoch(), ep_wp);
    assert!(matches!(
        mmu.read_bytes(addr, &mut [0u8; 4]),
        Err(MemAccessFault::Watchpoint {
            is_write: false,
            ..
        })
    ));
}
