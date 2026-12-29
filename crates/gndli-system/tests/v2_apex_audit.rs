//! Regression tests for adversarial audit #293 findings on `gndli-system`.

#![forbid(unsafe_code)]

use std::path::Path;

use gndli_core::{Address, ArchId, Varnode};
use gndli_emu::PagePerm;
use gndli_sleigh::{ContextState, DecodedInst, Decoder, PcodeInst, PcodeOp};
use gndli_system::error::SysExit;
use gndli_system::machine::{Chip, ChipConfig, Machine};
#[cfg(feature = "jit")]
use gndli_system::mmu::{Aarch64El3, ExceptionLevel};
use gndli_system::priv_guard::PrivGuard;
use gndli_system::snapshot_v4::{
    MAX_TOTAL_RAM_BYTES, MEMUSNP_MAGIC, MEMUSNP_VERSION, SnapshotV4, load_machine_bytes,
    save_machine_bytes,
};
use gndli_system::time::ChipId;
#[cfg(feature = "jit")]
use gndli_system::trust::SecurityState;

mod common_apex;
use common_apex::{RAM, ToyDecoder};

fn make_two_chip_machine() -> Machine {
    let mut m = Machine::new();
    for id in [0u16, 1u16] {
        let mut c = Chip::new(
            ChipConfig::new(ChipId(id), format!("c{id}")),
            ToyDecoder::new(ArchId::Aarch64, true),
        )
        .unwrap();
        c.map_ram(0x1000, 0x2000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        m.add_chip(c).unwrap();
    }
    m
}

#[test]
fn snapshot_v4_rejects_dev_zero_symlink_huge_ram_and_dup_frames() {
    // MAJOR #1: reject non-regular files (/dev/zero, directories) and symlinks.
    let dev_zero = Path::new("/dev/zero");
    if dev_zero.exists() {
        assert!(SnapshotV4::load_file(dev_zero).is_err());
    }
    assert!(SnapshotV4::load_file(&std::env::temp_dir()).is_err());

    let mut m = make_two_chip_machine();
    let base_snap = SnapshotV4::capture(&mut m).unwrap();

    // MAJOR #2: 4096 x 512 MiB = 2 TiB per chip rejected in from_bytes AND apply_to.
    let mut huge = base_snap.clone();
    huge.chips.get_mut(&ChipId(0)).unwrap().ram_ranges = (0..16u64)
        .map(|i| (i * MAX_TOTAL_RAM_BYTES, MAX_TOTAL_RAM_BYTES, 0xff))
        .collect();
    assert!(SnapshotV4::from_bytes(&huge.to_bytes().unwrap()).is_err());
    assert!(huge.apply_to(&mut m).is_err());
    assert!(!m.is_poisoned(), "rejected before mutating machine");

    // MAJOR #2: cross-chip cumulative ram_ranges > MAX_TOTAL_RAM_BYTES rejected.
    let mut cross = base_snap.clone();
    let half_plus = (MAX_TOTAL_RAM_BYTES / 2) + 0x1000;
    cross.chips.get_mut(&ChipId(0)).unwrap().ram_ranges = vec![(0x1000, half_plus, 0xff)];
    cross.chips.get_mut(&ChipId(1)).unwrap().ram_ranges = vec![(0x1000, half_plus, 0xff)];
    assert!(SnapshotV4::from_bytes(&cross.to_bytes().unwrap()).is_err());

    // MAJOR #2: overlapping ram_ranges within a single chip rejected.
    let mut overlap = base_snap.clone();
    overlap.chips.get_mut(&ChipId(0)).unwrap().ram_ranges =
        vec![(0x1000, 0x2000, 0xff), (0x2000, 0x2000, 0xff)];
    assert!(SnapshotV4::from_bytes(&overlap.to_bytes().unwrap()).is_err());

    // MINOR #4: duplicate FRAME_TIME and duplicate FRAME_FIDELITY rejected.
    let time_body = postcard::to_allocvec(&base_snap.time).unwrap();
    let fid_body = postcard::to_allocvec(&base_snap.fidelity).unwrap();
    for dup_kind in [1u8, 2u8] {
        let mut payload = Vec::new();
        for (k, b) in [
            (1u8, time_body.as_slice()),
            (2u8, fid_body.as_slice()),
            (
                dup_kind,
                if dup_kind == 1 {
                    time_body.as_slice()
                } else {
                    fid_body.as_slice()
                },
            ),
            (0xffu8, &[][..]),
        ] {
            payload.push(k);
            payload.extend_from_slice(&(b.len() as u32).to_le_bytes());
            payload.extend_from_slice(b);
        }
        let mut raw = Vec::new();
        raw.extend_from_slice(MEMUSNP_MAGIC);
        raw.extend_from_slice(&MEMUSNP_VERSION.to_le_bytes());
        raw.extend_from_slice(&1u32.to_le_bytes());
        raw.extend_from_slice(&4u32.to_le_bytes());
        raw.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        raw.extend_from_slice(&payload);
        raw.extend_from_slice(blake3::hash(&raw).as_bytes());
        assert!(SnapshotV4::from_bytes(&raw).is_err(), "dup kind {dup_kind}");
    }

    // Symlink rejected (Unix).
    #[cfg(unix)]
    {
        let pid = std::process::id();
        let target = std::env::temp_dir().join(format!("gndli_v4_tgt_{pid}.bin"));
        let link = std::env::temp_dir().join(format!("gndli_v4_lnk_{pid}.bin"));
        base_snap.save_file(&target).unwrap();
        let _rm_old = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(SnapshotV4::load_file(&link).is_err());
        let _rm1 = std::fs::remove_file(&link);
        let _rm2 = std::fs::remove_file(&target);
    }
}

#[test]
fn priv_level_clamped_and_exec_only_hlt_plus_el1_jit_guarded() {
    // MINOR #3: set_priv_level(Some(99)) clamps to 3 so v4 roundtrip succeeds.
    let mut m = make_two_chip_machine();
    m.chip_mut(ChipId(0)).unwrap().set_priv_level(Some(99));
    let bytes = save_machine_bytes(&mut m).unwrap();
    load_machine_bytes(&mut m, &bytes).unwrap();

    // MINOR #5a: exec_only 1-byte x86 self-branch (HLT 0xf4) traps at ring 3; 2-byte jmp . allowed.
    let dec = ToyDecoder::new(ArchId::X86_64, false);
    let mut x86 = Chip::new(ChipConfig::new(ChipId(0), "x"), dec.clone()).unwrap();
    x86.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
        .unwrap();
    x86.load_bytes(0x1000, &[0x10]).unwrap();
    x86.emu_mut().set_pc(Address::new(RAM, 0x1000));
    x86.set_priv_level(Some(0));
    assert!(matches!(
        x86.run_instructions(4).unwrap(),
        SysExit::TrustViolation { addr: 0x1000, .. }
    ));

    let jmp_dot = DecodedInst {
        addr: Address::new(RAM, 0x1000),
        len: 2,
        mnemonic: String::new(),
        operands_text: String::new(),
        ops: vec![PcodeInst {
            op: PcodeOp::Branch,
            output: None,
            inputs: vec![Varnode {
                space: RAM,
                offset: 0x1000,
                size: 8,
            }],
            target_space: None,
            user_op: None,
        }],
        delay_slot_bytes: 0,
        next_context: ContextState::default(),
        context_commits: Vec::new(),
    };
    assert!(
        PrivGuard::new()
            .check_decoded(dec.isa_info(), 0, &jmp_dot)
            .is_ok()
    );

    // MINOR #5b: EL1 with el3 attached and use_jit = true still traps MSR vbar_el2, x0.
    #[cfg(feature = "jit")]
    {
        let mut cfg = ChipConfig::new(ChipId(0), "ap-jit");
        cfg.use_jit = true;
        let mut ap = Chip::new(cfg, ToyDecoder::new(ArchId::Aarch64, true)).unwrap();
        ap.set_el3(Some(Aarch64El3::new(
            ExceptionLevel::El1,
            SecurityState::NonSecure,
        )));
        ap.map_ram(0x1000, 0x1000, PagePerm::RWX | PagePerm::INIT)
            .unwrap();
        ap.load_bytes(0x1000, &[0x11]).unwrap();
        ap.emu_mut().set_pc(Address::new(RAM, 0x1000));
        assert!(matches!(
            ap.run_instructions(4).unwrap(),
            SysExit::TrustViolation { addr: 0x1000, .. }
        ));
    }
}
