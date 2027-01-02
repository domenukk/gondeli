// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for [`super::ReturnAddressStack`].

use super::*;
use gndli_sleigh::ContextState;

#[test]
fn ras_wraparound_invalidation_and_domain_clear() {
    let mut ras = ReturnAddressStack::new();
    let digest = [0x11u8; 32];
    let caller = CompactBlockKey::new(0x1000, ContextState::default(), &digest);
    let ret_key = CompactBlockKey::new(0x1008, ContextState::default(), &digest);
    let dom_a = IbtcDomain {
        cache_epoch: 1,
        ctx: ContextState::default(),
        mmu_mode: 0,
        intercept_mask: 0,
        callother_epoch: 0,
        spec_digest: digest,
    };
    ras.domain = Some(dom_a);
    let sid = ras
        .alloc_callsite(caller, ret_key, 0xABCD_0000)
        .expect("site");
    assert_eq!(sid, 0);
    assert_eq!(ras.sites.as_ref().expect("sites")[0], 0xABCD_0000);

    // Simulate promotion `T1 -> T2` updating both `sites[0]` and active ring slot.
    ras.ring[1] = RasEntry {
        return_pc: 0x1008,
        entry_ptr: 0xABCD_0000,
    };
    ras.set_top(1);
    ras.on_block_installed(ret_key, 0xBEEF_0000, false, Some(0xABCD_0000));
    assert_eq!(ras.sites.as_ref().expect("sites")[0], 0xBEEF_0000);
    assert_eq!(ras.ring[1].entry_ptr, 0xBEEF_0000);

    // Domain switch clears ring and resets top, preserving domain-keyed site table.
    let dom_b = IbtcDomain {
        mmu_mode: 1,
        ..dom_a
    };
    if ras.domain.as_ref() != Some(&dom_b) {
        ras.clear_ring();
        ras.domain = Some(dom_b);
    }
    assert_eq!(ras.top, 0);
    assert_eq!(ras.ring[1], RasEntry::EMPTY);

    // Breakpoint on `0x1008` zeroes `sites[0]` and clears ring.
    ras.ring[2] = RasEntry {
        return_pc: 0x1008,
        entry_ptr: 0xBEEF_0000,
    };
    ras.on_breakpoint_change(0x1008);
    assert_eq!(ras.sites.as_ref().expect("sites")[0], 0);
    assert_eq!(ras.ring[2], RasEntry::EMPTY);

    // Full flush clears everything cleanly.
    ras.clear_all();
    assert_eq!(ras.next_site, 0);
    assert!(ras.by_target.is_empty());
    assert!(ras.by_owner.is_empty());
    assert_eq!(ras.ring[0].return_pc, crate::abi::RAS_INVALID_PC);

    // Replaced owners and failed compiles recycle ids, so long runs never exhaust sites.
    for round in 0..(RAS_MAX_SITES * 2) {
        let sid = ras
            .alloc_callsite(caller, ret_key, round)
            .expect("site never exhausted");
        assert!((sid as usize) < 2, "ids must be recycled, got {sid}");
        ras.detach_owner(caller);
        let reserved = ras.reserve_callsite(0).expect("reserve");
        ras.release_reserved(&[(ret_key, reserved)]);
    }
    assert!(ras.next_site <= 2);
}
