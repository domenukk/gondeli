// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for snapshot hardening and token-stage gating in `harness.rs`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
use gndli_emu::{Emulator, EmulatorConfig, PagePerm};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, RegisterDef, RegisterMap, SleighError, SpaceDef,
};

use super::{
    SNAPSHOT_MAGIC, SNAPSHOT_VERSION, SnapshotPayload, SnapshotRegion, load_emu_snapshot,
    save_emu_snapshot, should_enable_token_stage,
};
use crate::config::FuzzStrategyConfig;

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gndli-fuzz-{tag}-{}-{seq}", std::process::id()));
    let _rm = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct NoopDecoder {
    info: IsaInfo,
}

impl Decoder for NoopDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x11; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        _ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        Err(SleighError::Decode {
            addr,
            detail: "noop decoder".to_string(),
        })
    }
}

fn mini_emu(addr_bytes: u8) -> Emulator {
    let registers = RegisterMap::new(
        REG,
        vec![RegisterDef {
            name: "PC".into(),
            offset: 0,
            size: u32::from(addr_bytes),
        }],
    );
    let info = IsaInfo {
        language_id: "test:LE:64:default".to_string(),
        arch: if addr_bytes <= 4 {
            ArchId::X86
        } else {
            ArchId::X86_64
        },
        endian: Endianness::Little,
        addr_bits: u32::from(addr_bytes) * 8,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes,
                wordsize: 1,
                big_endian: false,
                is_default: true,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers,
        context_fields: Vec::new(),
        user_ops: Vec::new(),
        program_counter: Some("PC".to_string()),
        stack_pointer: None,
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    };
    let mut emu = Emulator::new(Arc::new(NoopDecoder { info }), EmulatorConfig::default());
    emu.set_pc(Address::new(RAM, 0x1000));
    emu
}

fn write_signed_snapshot(path: &std::path::Path, payload: &SnapshotPayload) {
    let body = postcard::to_allocvec(payload).expect("encode payload");
    let mut out = Vec::new();
    out.extend_from_slice(SNAPSHOT_MAGIC);
    out.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    out.extend_from_slice(&body);
    let tag = blake3::hash(&out);
    out.extend_from_slice(tag.as_bytes());
    fs::write(path, out).expect("write snapshot");
}

#[test]
fn load_emu_snapshot_rejects_symlink_and_non_regular_file() {
    let dir = unique_temp_dir("snap-sym");
    let real = dir.join("valid.gndlsnp");
    let mut emu = mini_emu(8);
    let payload = SnapshotPayload {
        cpu: emu.cpu().clone(),
        shadow_stack: emu.shadow_stack().clone(),
        regions: vec![SnapshotRegion {
            space: RAM.0,
            addr: 0x2000,
            perm_bits: PagePerm::RW.bits(),
            bytes: vec![1, 2, 3, 4],
        }],
    };
    write_signed_snapshot(&real, &payload);

    // Directory is rejected.
    assert!(load_emu_snapshot(&dir, &mut emu).is_err());

    #[cfg(unix)]
    {
        let link = dir.join("link.gndlsnp");
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        assert!(load_emu_snapshot(&link, &mut emu).is_err());
        let mut probe = [0u8; 4];
        assert!(
            emu.mmu_mut()
                .read_bytes(Address::new(RAM, 0x2000), &mut probe)
                .is_err(),
            "rejected symlink snapshot must not map region"
        );
    }

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn load_emu_snapshot_rejects_invalid_space_and_bounds_atomically() {
    let dir = unique_temp_dir("snap-space");
    let path = dir.join("bad.gndlsnp");
    let mut emu = mini_emu(8);
    emu.set_pc(Address::new(RAM, 0x1111));
    let mut crafted_cpu = emu.cpu().clone();
    crafted_cpu.pc = Address::new(RAM, 0x9999);

    let bad_spaces = [999u16, CONST.0, REG.0, UNIQUE.0];
    for bad_space in bad_spaces {
        let payload = SnapshotPayload {
            cpu: crafted_cpu.clone(),
            shadow_stack: emu.shadow_stack().clone(),
            regions: vec![
                SnapshotRegion {
                    space: RAM.0,
                    addr: 0x3000,
                    perm_bits: PagePerm::RW.bits(),
                    bytes: vec![0xaa, 0xbb],
                },
                SnapshotRegion {
                    space: bad_space,
                    addr: 0x4000,
                    perm_bits: PagePerm::RW.bits(),
                    bytes: vec![0xcc],
                },
            ],
        };
        write_signed_snapshot(&path, &payload);
        assert!(
            load_emu_snapshot(&path, &mut emu).is_err(),
            "expected space {bad_space} rejection"
        );
        // Atomicity: neither the valid first region nor CPU PC was mutated.
        assert_eq!(emu.cpu().pc.offset, 0x1111);
        let mut probe = [0u8; 2];
        assert!(
            emu.mmu_mut()
                .read_bytes(Address::new(RAM, 0x3000), &mut probe)
                .is_err()
        );
    }

    // Invalid PC address space.
    let mut bad_pc_cpu = emu.cpu().clone();
    bad_pc_cpu.pc = Address::new(REG, 0);
    write_signed_snapshot(
        &path,
        &SnapshotPayload {
            cpu: bad_pc_cpu,
            shadow_stack: emu.shadow_stack().clone(),
            regions: Vec::new(),
        },
    );
    assert!(load_emu_snapshot(&path, &mut emu).is_err());

    // u64 offset + len overflow.
    write_signed_snapshot(
        &path,
        &SnapshotPayload {
            cpu: crafted_cpu.clone(),
            shadow_stack: emu.shadow_stack().clone(),
            regions: vec![SnapshotRegion {
                space: RAM.0,
                addr: u64::MAX - 1,
                perm_bits: PagePerm::RW.bits(),
                bytes: vec![1, 2, 3, 4],
            }],
        },
    );
    assert!(load_emu_snapshot(&path, &mut emu).is_err());

    // Internal IN_CODE_CACHE bit rejected.
    write_signed_snapshot(
        &path,
        &SnapshotPayload {
            cpu: crafted_cpu,
            shadow_stack: emu.shadow_stack().clone(),
            regions: vec![SnapshotRegion {
                space: RAM.0,
                addr: 0x3000,
                perm_bits: (PagePerm::RX | PagePerm::IN_CODE_CACHE).bits(),
                bytes: vec![0x90],
            }],
        },
    );
    assert!(load_emu_snapshot(&path, &mut emu).is_err());

    // 32-bit address space upper bound enforced.
    let mut emu32 = mini_emu(4);
    write_signed_snapshot(
        &path,
        &SnapshotPayload {
            cpu: emu32.cpu().clone(),
            shadow_stack: emu32.shadow_stack().clone(),
            regions: vec![SnapshotRegion {
                space: RAM.0,
                addr: 1u64 << 32,
                perm_bits: PagePerm::RW.bits(),
                bytes: vec![1],
            }],
        },
    );
    assert!(load_emu_snapshot(&path, &mut emu32).is_err());

    // Truncated file rejected without mutating emulator.
    fs::write(&path, b"GNDLSNP1").expect("write truncated");
    assert!(load_emu_snapshot(&path, &mut emu).is_err());
    assert_eq!(emu.cpu().pc.offset, 0x1111);

    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn should_enable_token_stage_skips_empty_token_lists() {
    let mut cfg = FuzzStrategyConfig::default();
    assert!(cfg.enable_tokens);
    assert!(!should_enable_token_stage(&cfg));

    cfg.tokens = vec![Vec::new()];
    assert!(!should_enable_token_stage(&cfg));

    cfg.tokens = vec![Vec::new(), b"MAGIC".to_vec()];
    assert!(should_enable_token_stage(&cfg));

    cfg.enable_tokens = false;
    assert!(!should_enable_token_stage(&cfg));
}

#[test]
fn save_emu_snapshot_is_atomic_and_rejects_symlinks() {
    let dir = unique_temp_dir("snap-save");
    let snap = dir.join("state.gndlsnp");
    let mut emu = mini_emu(8);
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x2000),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(RAM, 0x2000), b"GONDELI!", true)
        .expect("write");

    save_emu_snapshot(&snap, &mut emu, &[(RAM, 0x2000, 8, PagePerm::RW)]).expect("save");
    let entries: Vec<String> = fs::read_dir(&dir)
        .expect("read_dir")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .into_string()
                .expect("utf8 filename")
        })
        .collect();
    assert_eq!(entries, vec!["state.gndlsnp".to_string()]);

    let mut emu2 = mini_emu(8);
    load_emu_snapshot(&snap, &mut emu2).expect("load");
    let mut got = [0u8; 8];
    emu2.mmu_mut()
        .read_bytes(Address::new(RAM, 0x2000), &mut got)
        .expect("read");
    assert_eq!(&got, b"GONDELI!");

    // Directory target rejected.
    assert!(save_emu_snapshot(&dir, &mut emu, &[(RAM, 0x2000, 8, PagePerm::RW)]).is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let victim = dir.join("victim.bin");
        fs::write(&victim, b"KEEP").expect("write victim");
        let link_target = dir.join("link.gndlsnp");
        symlink(&victim, &link_target).expect("symlink target");
        assert!(
            save_emu_snapshot(&link_target, &mut emu, &[(RAM, 0x2000, 8, PagePerm::RW)]).is_err()
        );
        assert_eq!(fs::read(&victim).expect("read victim"), b"KEEP");

        let real_sub = dir.join("real_sub");
        fs::create_dir_all(&real_sub).expect("mkdir sub");
        let link_parent = dir.join("link_sub");
        symlink(&real_sub, &link_parent).expect("symlink parent");
        let via_link = link_parent.join("out.gndlsnp");
        assert!(save_emu_snapshot(&via_link, &mut emu, &[(RAM, 0x2000, 8, PagePerm::RW)]).is_err());
        assert!(!real_sub.join("out.gndlsnp").exists());
    }

    let _rm = fs::remove_dir_all(&dir);
}
