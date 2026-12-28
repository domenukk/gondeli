//! Roundtrip, tamper-rejection, determinism, and SMC invalidation tests for `PackedShardCache`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{AddrRange, Address, BlockId, DEFAULT_RAM_SPACE};
use gndli_lift::{
    BasicBlock, DEFAULT_SHARD_COUNT, LiftCache, LiftError, LiftedInst, MAX_SHARD_COUNT,
    PACKED_SHARD_MAGIC, PackedShardCache, decode_packed_shard, encode_packed_shard,
    shard_index_for_addr,
};
use gndli_sleigh::{ContextState, DecodedInst};

static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let n = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "gndli_packed_cache_{tag}_{}_{n}",
        std::process::id()
    ));
    let _rm = fs::remove_dir_all(&dir);
    dir
}

fn make_inst(spec: [u8; 32], offset: u64, raw: &[u8]) -> LiftedInst {
    let addr = Address::new(DEFAULT_RAM_SPACE, offset);
    let decoded = DecodedInst {
        addr,
        len: raw.len() as u8,
        mnemonic: "NOP".to_string(),
        operands_text: String::new(),
        ops: Vec::new(),
        delay_slot_bytes: 0,
        next_context: ContextState::ZERO,
        context_commits: Vec::new(),
    };
    LiftedInst::from_decoded(spec, ContextState::ZERO, raw, decoded).expect("from_decoded")
}

#[test]
fn packed_shard_roundtrip_blocks_and_no_file_storm() {
    let dir = temp_dir("roundtrip");
    let spec = [0x42u8; 32];
    let cache = PackedShardCache::open_default(&dir).expect("open empty");
    assert_eq!(cache.shard_count(), DEFAULT_SHARD_COUNT);
    assert!(cache.is_empty());
    assert!(!dir.exists(), "empty open must not create dir lazily");

    // Insert 500 entries; must create at most 64 shard files (never 500!).
    for i in 0..500u64 {
        let raw = [(i & 0xff) as u8, 0x90];
        cache.put(make_inst(spec, 0x1000 + i * 2, &raw));
    }
    let blk_inst = make_inst(spec, 0x9000, &[0x90, 0xc3]);
    let block = BasicBlock {
        id: BlockId(7),
        range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x9000, 2).expect("range"),
        insts: vec![blk_inst],
        edges: Vec::new(),
    };
    cache.put_block(spec, block.clone());
    assert_eq!(cache.len(), 500);
    assert!(cache.dirty_shard_count() > 0);
    assert!(cache.dirty_shard_count() <= DEFAULT_SHARD_COUNT);

    let written = cache.save().expect("save");
    assert!(written > 0 && written <= DEFAULT_SHARD_COUNT);
    assert_eq!(cache.dirty_shard_count(), 0);
    assert_eq!(cache.save().expect("second save"), 0);

    let file_count = fs::read_dir(&dir).expect("read_dir").flatten().count();
    assert!(
        file_count <= DEFAULT_SHARD_COUNT,
        "expected <= {DEFAULT_SHARD_COUNT} shard files, got {file_count}"
    );
    // Verify GLSH magic on every shard file.
    for entry in fs::read_dir(&dir).expect("read_dir").flatten() {
        let bytes = fs::read(entry.path()).expect("read shard");
        assert_eq!(&bytes[..4], &PACKED_SHARD_MAGIC);
    }

    // Reopen and verify all 500 instructions + cached block hit.
    let reopened = PackedShardCache::open_default(&dir).expect("reopen");
    assert_eq!(reopened.len(), 500);
    for i in 0..500u64 {
        let raw = [(i & 0xff) as u8, 0x90];
        let got = reopened
            .get_verified(
                spec,
                Address::new(DEFAULT_RAM_SPACE, 0x1000 + i * 2),
                ContextState::ZERO,
                &mut |_, _| Some(raw.to_vec()),
            )
            .expect("hit after reopen");
        assert_eq!(got.key.bytes_len, 2);
    }
    let got_blk = reopened
        .get_block_verified(
            spec,
            Address::new(DEFAULT_RAM_SPACE, 0x9000),
            ContextState::ZERO,
            &mut |_, _| Some(vec![0x90, 0xc3]),
        )
        .expect("block hit");
    assert_eq!(got_blk, block);
    assert_eq!(reopened.stats().cache_hits, 500);
    assert_eq!(reopened.stats().cache_misses, 0);

    let _cleanup = fs::remove_dir_all(&dir);
}

#[test]
fn packed_shard_deterministic_bytes_independent_of_insert_order() {
    let dir_a = temp_dir("det_a");
    let dir_b = temp_dir("det_b");
    let spec = [0x11u8; 32];
    let a = PackedShardCache::open(&dir_a, 8).expect("a");
    let b = PackedShardCache::open(&dir_b, 8).expect("b");
    for i in 0..64u64 {
        a.put(make_inst(spec, 0x2000 + i, &[(i as u8)]));
    }
    for i in (0..64u64).rev() {
        b.put(make_inst(spec, 0x2000 + i, &[(i as u8)]));
    }
    a.save().expect("save a");
    b.save().expect("save b");
    for id in 0..8 {
        let pa = a.shard_path(id);
        let pb = b.shard_path(id);
        assert_eq!(pa.exists(), pb.exists());
        if pa.exists() {
            assert_eq!(fs::read(pa).expect("ra"), fs::read(pb).expect("rb"));
        }
    }
    let _ca = fs::remove_dir_all(&dir_a);
    let _cb = fs::remove_dir_all(&dir_b);
}

#[test]
fn packed_shard_rejects_tampering_truncation_swap_and_count_mismatch() {
    let dir = temp_dir("tamper");
    let spec = [0x99u8; 32];
    assert!(matches!(
        PackedShardCache::open(&dir, 0),
        Err(LiftError::CorruptCache(_))
    ));
    assert!(matches!(
        PackedShardCache::open(&dir, MAX_SHARD_COUNT + 1),
        Err(LiftError::CorruptCache(_))
    ));

    let cache = PackedShardCache::open(&dir, 4).expect("open");
    let addr = Address::new(DEFAULT_RAM_SPACE, 0x4000);
    cache.put(make_inst(spec, 0x4000, &[0x90]));
    cache.save().expect("save");

    let sid = shard_index_for_addr(addr, 4);
    let path = cache.shard_path(sid);
    let good = fs::read(&path).expect("read good");

    // Wrong shard count on reopen.
    assert!(matches!(
        PackedShardCache::open(&dir, 8),
        Err(LiftError::CorruptCache(_))
    ));

    // Flip 1 bit in header, payload, and footer.
    for pos in [0, 4, 8, good.len() / 2, good.len() - 1] {
        let mut bad = good.clone();
        bad[pos] ^= 0x01;
        fs::write(&path, &bad).expect("write bad");
        assert!(
            matches!(
                PackedShardCache::open(&dir, 4),
                Err(LiftError::CorruptCache(_))
            ),
            "expected tamper rejection at byte {pos}"
        );
    }

    // Truncated shard.
    fs::write(&path, &good[..good.len() - 1]).expect("write trunc");
    assert!(matches!(
        PackedShardCache::open(&dir, 4),
        Err(LiftError::CorruptCache(_))
    ));

    // Trailing byte.
    let mut trail = good.clone();
    trail.push(0);
    fs::write(&path, &trail).expect("write trail");
    assert!(matches!(
        PackedShardCache::open(&dir, 4),
        Err(LiftError::CorruptCache(_))
    ));

    // Swapping shard file to a different shard index is rejected.
    let other_id = (sid + 1) % 4;
    fs::write(&path, &good).expect("restore");
    fs::write(cache.shard_path(other_id), &good).expect("swap");
    assert!(matches!(
        PackedShardCache::open(&dir, 4),
        Err(LiftError::CorruptCache(_))
    ));

    // Direct encode/decode rejects mis-sharded entry even with valid BLAKE3 footer.
    let inst = make_inst(spec, 0x4000, &[0x90]);
    let mis = encode_packed_shard(other_id as u32, 4, &[inst], &[]).expect("encode");
    assert!(matches!(
        decode_packed_shard(other_id as u32, 4, &mis),
        Err(LiftError::CorruptCache(_))
    ));

    let _cleanup = fs::remove_dir_all(&dir);
}

#[test]
fn packed_shard_smc_and_range_invalidation() {
    let dir = temp_dir("smc");
    let spec = [0x55u8; 32];
    let cache = PackedShardCache::open(&dir, 8).expect("open");
    cache.put(make_inst(spec, 0x1000, &[0x90, 0x90]));
    cache.put(make_inst(spec, 0x1002, &[0xc3]));
    cache.put(make_inst(spec, 0x2000, &[0xcc]));
    let blk = BasicBlock {
        id: BlockId(1),
        range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x3000, 1).expect("r"),
        insts: vec![make_inst(spec, 0x3000, &[0x90])],
        edges: Vec::new(),
    };
    cache.put_block(spec, blk);
    cache.save().expect("save");

    // SMC: live memory at 0x1000 changed from [0x90, 0x90] to [0xcc, 0x90].
    let hit = cache.get_verified(
        spec,
        Address::new(DEFAULT_RAM_SPACE, 0x1000),
        ContextState::ZERO,
        &mut |_, _| Some(vec![0xcc, 0x90]),
    );
    assert!(hit.is_none(), "SMC must evict stale instruction");
    assert!(cache.dirty_shard_count() >= 1);

    // SMC on cached block.
    let bhit = cache.get_block_verified(
        spec,
        Address::new(DEFAULT_RAM_SPACE, 0x3000),
        ContextState::ZERO,
        &mut |_, _| Some(vec![0xc3]),
    );
    assert!(bhit.is_none(), "SMC must evict stale block");

    // Range invalidation removes 0x1002 (keeps 0x2000).
    cache.invalidate_range(AddrRange::from_len(DEFAULT_RAM_SPACE, 0x1002, 1).expect("r"));
    cache.save().expect("save after smc");

    let reopened = PackedShardCache::open(&dir, 8).expect("reopen");
    assert_eq!(reopened.len(), 1);
    assert!(
        reopened
            .get_verified(
                spec,
                Address::new(DEFAULT_RAM_SPACE, 0x2000),
                ContextState::ZERO,
                &mut |_, _| Some(vec![0xcc]),
            )
            .is_some()
    );

    // invalidate_all clears disk shards on save.
    reopened.invalidate_all();
    reopened.save().expect("save clear");
    let remaining = fs::read_dir(&dir).expect("read_dir").flatten().count();
    assert_eq!(remaining, 0);

    let _cleanup = fs::remove_dir_all(&dir);
}

#[test]
fn packed_shard_rejects_oversized_file_extra_shards_and_bad_put_block() {
    use gndli_lift::{MAX_PACKED_SHARD_BYTES, PACKED_SHARD_HEADER_LEN, PACKED_SHARD_TAG_LEN};

    let dir = temp_dir("bounds");
    fs::create_dir_all(&dir).expect("mkdir");
    let max_frame = (PACKED_SHARD_HEADER_LEN as u64)
        + (MAX_PACKED_SHARD_BYTES as u64)
        + (PACKED_SHARD_TAG_LEN as u64);
    let oversized = dir.join("shard_0000.glsh");
    let f = fs::File::create(&oversized).expect("create sparse");
    f.set_len(max_frame + 1).expect("set_len");
    drop(f);
    assert!(matches!(
        PackedShardCache::open(&dir, 4),
        Err(LiftError::CorruptCache(_))
    ));
    let _rm = fs::remove_file(&oversized);

    // Extra shard file outside configured smaller shard_count is rejected.
    let cache4 = PackedShardCache::open(&dir, 4).expect("open 4");
    for i in 0..32u64 {
        cache4.put(make_inst([0x77u8; 32], 0x5000 + i, &[0x90]));
    }
    cache4.save().expect("save 4");
    assert!(matches!(
        PackedShardCache::open(&dir, 2),
        Err(LiftError::CorruptCache(_))
    ));

    // put_block rejects inconsistent spec_digest so save() + open() never breaks.
    let dir_b = temp_dir("bad_blk");
    let cb = PackedShardCache::open(&dir_b, 4).expect("open b");
    let bad_blk = BasicBlock {
        id: BlockId(9),
        range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x6000, 1).expect("r"),
        insts: vec![make_inst([0x11u8; 32], 0x6000, &[0x90])],
        edges: Vec::new(),
    };
    cb.put_block([0x22u8; 32], bad_blk);
    assert_eq!(cb.dirty_shard_count(), 0);
    assert_eq!(cb.save().expect("save b"), 0);
    assert!(PackedShardCache::open(&dir_b, 4).is_ok());

    let _c1 = fs::remove_dir_all(&dir);
    let _c2 = fs::remove_dir_all(&dir_b);
}

#[test]
fn packed_shard_get_block_verified_prevents_toctou_race() {
    let dir = temp_dir("toctou");
    let spec = [0x33u8; 32];
    let entry = Address::new(DEFAULT_RAM_SPACE, 0x7000);
    let cache = PackedShardCache::open(&dir, 4).expect("open");

    let mk_blk = |id: u64, byte: u8| BasicBlock {
        id: BlockId(id),
        range: AddrRange::from_len(DEFAULT_RAM_SPACE, 0x7000, 1).expect("r"),
        insts: vec![make_inst(spec, 0x7000, &[byte])],
        edges: Vec::new(),
    };

    // Case 1: mem_peek verifies old bytes, but a concurrent put_block replaces the entry -> must return None.
    cache.put_block(spec, mk_blk(1, 0x90));
    let res = cache.get_block_verified(spec, entry, ContextState::ZERO, &mut |_, _| {
        cache.put_block(spec, mk_blk(2, 0xc3));
        Some(vec![0x90])
    });
    assert!(
        res.is_none(),
        "must not return unverified replacement block"
    );

    // Case 2: mem_peek rejects old bytes, concurrent put_block installs fresh valid block -> must NOT evict fresh block.
    cache.put_block(spec, mk_blk(3, 0x90));
    let res2 = cache.get_block_verified(spec, entry, ContextState::ZERO, &mut |_, _| {
        cache.put_block(spec, mk_blk(4, 0xcc));
        Some(vec![0xcc])
    });
    assert!(res2.is_none());
    let fresh = cache
        .get_block_verified(spec, entry, ContextState::ZERO, &mut |_, _| {
            Some(vec![0xcc])
        })
        .expect("fresh replacement block must remain cached");
    assert_eq!(fresh.id, BlockId(4));

    let _cleanup = fs::remove_dir_all(&dir);
}
