// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `gndli-core` masked-byte/nibble/multi-pattern scanning and
//! `MemoryImage::patch_bytes` `zero_fill` semantics.

#![forbid(unsafe_code)]

use gndli_core::{
    AddrRange, Address, ArchId, BytePattern, DEFAULT_RAM_SPACE, Endianness, MAX_PATTERN_LEN,
    MaskedByte, MemoryImage, PatternError, PatternMatch, PatternSet, Perms, ProgramDb, Provenance,
    ProvenanceKind, ScanOptions, Segment,
};

fn test_prov() -> Provenance {
    Provenance::certain(ProvenanceKind::User, "w13_pattern")
}

#[test]
fn parse_validates_syntax_wildcards_nibbles_and_errors() {
    let pat = BytePattern::parse("48 89 ?? 4? ?a 0xc3 0x0f1f").expect("parse");
    assert_eq!(pat.len(), 8);
    assert_eq!(pat.atoms()[0], MaskedByte::exact(0x48));
    assert_eq!(pat.atoms()[2], MaskedByte::wildcard());
    assert_eq!(pat.atoms()[3], MaskedByte::new(0x40, 0xf0));
    assert_eq!(pat.atoms()[4], MaskedByte::new(0x0a, 0x0f));
    assert_eq!(pat.atoms()[5], MaskedByte::exact(0xc3));
    assert_eq!(pat.atoms()[6], MaskedByte::exact(0x0f));
    assert_eq!(pat.atoms()[7], MaskedByte::exact(0x1f));

    assert_eq!(BytePattern::parse("   \t\n "), Err(PatternError::Empty));
    assert_eq!(
        BytePattern::parse("?? ?? **"),
        Err(PatternError::AllWildcard)
    );
    assert!(matches!(
        BytePattern::parse("48 9 c3"),
        Err(PatternError::OddNibbles { .. })
    ));
    assert!(matches!(
        BytePattern::parse("?"),
        Err(PatternError::OddNibbles { .. })
    ));
    assert!(matches!(
        BytePattern::parse("48 gg c3"),
        Err(PatternError::InvalidHex { .. })
    ));
    assert!(matches!(
        BytePattern::parse("0x"),
        Err(PatternError::InvalidHex { .. })
    ));

    let too_long = vec![0x90u8; MAX_PATTERN_LEN + 1];
    assert_eq!(
        BytePattern::from_exact(&too_long),
        Err(PatternError::TooLong {
            len: MAX_PATTERN_LEN + 1,
            max: MAX_PATTERN_LEN,
        })
    );
    assert_eq!(
        BytePattern::from_bytes_and_masks(&[1, 2], &[0xff]),
        Err(PatternError::LengthMismatch {
            bytes_len: 2,
            masks_len: 1,
        })
    );
}

#[test]
fn swar_rare_anchor_and_nibble_only_patterns_match_reference() {
    let mut hay = vec![0x00u8; 257];
    // Place non-overlapping matches spanning unaligned SWAR word boundaries and the scalar tail.
    let targets = [0usize, 7, 16, 23, 63, 129, 250];
    for (idx, &pos) in targets.iter().enumerate() {
        hay[pos] = 0x48;
        hay[pos + 1] = 0x89;
        hay[pos + 2] = (idx as u8).wrapping_mul(37);
        hay[pos + 3] = 0x40 | ((idx as u8) & 0x0f);
        hay[pos + 4] = 0xc3;
    }

    let pat = BytePattern::parse("48 89 ?? 4? c3").expect("pat");
    assert_eq!(pat.find_first(&hay), Some(0));
    assert_eq!(pat.find_all(&hay), targets.to_vec());

    // Partial-nibble-only pattern (no 0xff byte) exercises masked SWAR path.
    let nib_pat = BytePattern::parse("4? ?9 ?? 4? ?3").expect("nib");
    assert_eq!(nib_pat.find_all(&hay), targets.to_vec());

    // Alignment and max_matches filtering.
    let aligned = pat.find_all_with_options(
        &hay,
        0x1000,
        ScanOptions {
            executable_only: false,
            max_matches: 2,
            align: 8,
        },
    );
    assert_eq!(aligned, vec![0, 16]);

    // Overlapping matches are all reported in ascending order.
    let overlap_pat = BytePattern::parse("aa a?").expect("overlap");
    assert_eq!(
        overlap_pat.find_all(&[0xaa, 0xaa, 0xaa, 0xaf]),
        vec![0, 1, 2]
    );
}

#[test]
fn pattern_set_combines_aho_corasick_exact_runs_and_nibble_dispatch() {
    let set = PatternSet::parse_all(&[
        "48 89 e5",    // AC exact run (len 3)
        "48 89 ?? c3", // AC exact run (len 2) + wildcard + trailing exact
        "5? ?1",       // Nibble-only 1-byte bucket dispatch
        "?? d7 ??",    // Single exact byte (len 1) dispatch
    ])
    .expect("set");
    assert_eq!(set.len(), 4);

    let mut db = ProgramDb::new(ArchId::X86_64, Endianness::Little);
    let text_bytes = vec![
        0x90, 0x48, 0x89, 0xe5, // offset 1: pat 0
        0x48, 0x89, 0xaa, 0xc3, // offset 4: pat 1
        0x5f, 0xa1, 0x11, 0xd7, 0x22, // offset 8: pat 2; offset 10: pat 3
    ];
    let data_bytes = vec![0x48, 0x89, 0xe5, 0x00];

    let mut tx = db.begin();
    tx.add_segment(
        Segment::initialized(
            AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1000 + text_bytes.len() as u64)
                .expect("r1"),
            Perms::RX,
            ".text",
            Some(0),
            text_bytes,
            test_prov(),
        )
        .expect("seg1"),
    )
    .expect("add1");
    tx.add_segment(
        Segment::initialized(
            AddrRange::new(DEFAULT_RAM_SPACE, 0x2000, 0x2000 + data_bytes.len() as u64)
                .expect("r2"),
            Perms::RW,
            ".data",
            Some(0x100),
            data_bytes,
            test_prov(),
        )
        .expect("seg2"),
    )
    .expect("add2");
    let _rev = tx.commit().expect("commit");
    let view = db.view();

    let all = set.find_in_memory(&view, ScanOptions::default());
    assert_eq!(
        all,
        vec![
            PatternMatch {
                pattern_id: 0,
                addr: Address::new(DEFAULT_RAM_SPACE, 0x1001),
                len: 3,
            },
            PatternMatch {
                pattern_id: 1,
                addr: Address::new(DEFAULT_RAM_SPACE, 0x1004),
                len: 4,
            },
            PatternMatch {
                pattern_id: 2,
                addr: Address::new(DEFAULT_RAM_SPACE, 0x1008),
                len: 2,
            },
            PatternMatch {
                pattern_id: 3,
                addr: Address::new(DEFAULT_RAM_SPACE, 0x100a),
                len: 3,
            },
            PatternMatch {
                pattern_id: 0,
                addr: Address::new(DEFAULT_RAM_SPACE, 0x2000),
                len: 3,
            },
        ]
    );

    let exec_only = set.find_in_memory(
        &view,
        ScanOptions {
            executable_only: true,
            max_matches: 16,
            align: 1,
        },
    );
    assert_eq!(exec_only.len(), 4);
    assert!(exec_only.iter().all(|m| m.addr.offset < 0x2000));

    let capped = set.find_in_memory(
        &view,
        ScanOptions {
            executable_only: false,
            max_matches: 2,
            align: 1,
        },
    );
    assert_eq!(capped.len(), 2);
    assert_eq!(capped[0].addr.offset, 0x1001);
    assert_eq!(capped[1].addr.offset, 0x1004);
}

#[test]
fn patch_bytes_clears_zero_fill_when_fully_materialized_and_preserves_file_offset() {
    let mut img = MemoryImage::new();
    // 1. Inline segment erroneously marked `zero_fill = true` with full backing: patching clears
    //    `zero_fill` while preserving `file_offset`.
    let seg_a = Segment::new(
        AddrRange::new(DEFAULT_RAM_SPACE, 0x1000, 0x1004).expect("r"),
        Perms::RW,
        ".patched",
        Some(0x40),
        true,
        vec![0x11, 0x22, 0x33, 0x44],
        test_prov(),
    )
    .expect("seg_a");
    img.add_segment(seg_a).expect("add_a");
    img.patch_bytes(Address::new(DEFAULT_RAM_SPACE, 0x1001), &[0x90, 0x90])
        .expect("patch_a");
    let after_a = img
        .segment_at(Address::new(DEFAULT_RAM_SPACE, 0x1000))
        .expect("after_a");
    assert!(!after_a.zero_fill);
    assert_eq!(after_a.file_offset, Some(0x40));
    assert_eq!(after_a.bytes.as_ref(), &[0x11, 0x90, 0x90, 0x44]);

    // 2. Sparse `.bss` segment: partial patch keeps `zero_fill = true` for unpatched tail,
    //    full materialization clears `zero_fill = false`.
    let seg_b = Segment::zero_filled(
        AddrRange::new(DEFAULT_RAM_SPACE, 0x2000, 0x2008).expect("rb"),
        Perms::RW,
        ".bss",
        test_prov(),
    )
    .expect("seg_b");
    img.add_segment(seg_b).expect("add_b");
    img.patch_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2000), &[0xaa, 0xbb])
        .expect("partial_bss");
    let mid_b = img
        .segment_at(Address::new(DEFAULT_RAM_SPACE, 0x2000))
        .expect("mid_b");
    assert!(mid_b.zero_fill);
    assert_eq!(
        img.read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2000), 8)
            .expect("read_mid_b"),
        vec![0xaa, 0xbb, 0, 0, 0, 0, 0, 0]
    );
    img.patch_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2006), &[0xcc, 0xdd])
        .expect("full_bss");
    let end_b = img
        .segment_at(Address::new(DEFAULT_RAM_SPACE, 0x2000))
        .expect("end_b");
    assert!(!end_b.zero_fill);
    assert_eq!(end_b.initialized_len, 8);
    assert_eq!(
        img.read_bytes(Address::new(DEFAULT_RAM_SPACE, 0x2000), 8)
            .expect("read_end_b"),
        vec![0xaa, 0xbb, 0, 0, 0, 0, 0xcc, 0xdd]
    );
}
