// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-9 regression tests for zero-page-cached `SnapshotV4` / `WorldSnapshot` capture & restore,
//! `FastCoreSnapshot` dirty-log epoch reuse soundness, and JSON-unified `WorldSpec::from_toml`.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId};
use gndli_emu::{Emulator, EmulatorConfig, PAGE_SIZE, PagePerm};
use gndli_system::{
    Aarch64Vmsa, AccessKind, Armv7LpaeMmu, Armv7Mmu, BusTxn, Chip, ChipConfig, ChipId,
    ChipTranslator, FirewallAction, FirewallPolicy, IoPortRouter, Machine, Peripheral, Pl011Uart,
    RiscvSv, SecurityState, SnapshotV4, Uart16550, UserProcessChipNode, VirtioConsole,
    WorldRuntime, WorldSnapshot, WorldSpec, X86Paging,
};

mod common_apex;
use common_apex::{RAM, ToyDecoder};

const BASE_RAM: u64 = 0x1000_0000;
const ALT_RAM: u64 = 0x2000_0000;
const BIG_WINDOW: u64 = 8 * 1024 * 1024;
const SMALL_WINDOW: u64 = 16 * 1024;
const TEST_PAGE_SIZE: u64 = PAGE_SIZE as u64;

fn make_chip(id: u16, name: &str, size: u64) -> Chip {
    let dec = ToyDecoder::new(ArchId::Aarch64, true);
    let mut cfg = ChipConfig::new(ChipId(id), name);
    cfg.clock_hz = 1_000_000;
    let mut chip = Chip::new(cfg, dec).expect("create chip");
    chip.map_ram(BASE_RAM, size, PagePerm::RWX | PagePerm::INIT)
        .expect("map primary ram");
    chip.emu_mut().set_pc(Address::new(RAM, BASE_RAM));
    chip
}

#[test]
fn snapshot_v4_zero_page_cache_skips_zeros_and_clears_stale_pages() {
    let mut machine = Machine::new();
    let mut chip = make_chip(0, "c0", BIG_WINDOW);
    chip.map_ram(ALT_RAM, SMALL_WINDOW, PagePerm::RW | PagePerm::INIT)
        .expect("map alt ram");

    // Seed three non-zero pages across both distinct-permission windows, plus one zeroed-back page.
    let p_a = BASE_RAM + 3 * TEST_PAGE_SIZE;
    let p_b = BASE_RAM + 1_025 * TEST_PAGE_SIZE;
    let p_zeroed = BASE_RAM + 7 * TEST_PAGE_SIZE;
    let p_alt = ALT_RAM + TEST_PAGE_SIZE;
    chip.load_phys(p_a, b"ALPHA").expect("seed a");
    chip.load_phys(p_b, b"BRAVO").expect("seed b");
    chip.load_phys(p_zeroed, b"TEMP!").expect("seed temp");
    chip.load_phys(p_zeroed, &[0u8; 5]).expect("zero temp back");
    chip.load_phys(p_alt + 4090, b"OMEGA!").expect("seed alt");
    machine.add_chip(chip).expect("add chip");

    let snap = SnapshotV4::capture(&mut machine).expect("capture v4");
    assert_eq!(snap.pages.len(), 3, "only the 3 non-zero pages stored");
    let captured_pfns: BTreeSet<u64> = snap.pages.iter().map(|p| p.pfn).collect();
    assert!(captured_pfns.contains(&(p_a >> 12)));
    assert!(captured_pfns.contains(&(p_b >> 12)));
    assert!(captured_pfns.contains(&(p_alt >> 12)));

    let wire = snap.to_bytes().expect("encode v4");
    let digest_before = machine.state_digest();

    // Mutate an existing page and dirty a previously all-zero page in each window.
    let p_stale_main = BASE_RAM + 512 * TEST_PAGE_SIZE;
    let p_stale_alt = ALT_RAM;
    {
        let c0 = machine.chip_mut(ChipId(0)).expect("c0");
        c0.load_phys(p_a, b"WRONG").expect("mutate a");
        c0.load_phys(p_stale_main, b"STALE1").expect("dirty main");
        c0.load_phys(p_stale_alt, b"STALE2").expect("dirty alt");
    }
    assert_ne!(machine.state_digest(), digest_before);

    let decoded = SnapshotV4::from_bytes(&wire).expect("decode v4");
    decoded.apply_to(&mut machine).expect("apply v4");
    assert_eq!(machine.state_digest(), digest_before);

    let c0 = machine.chip_mut(ChipId(0)).expect("c0");
    let mut buf = [0u8; 6];
    c0.read_ram(p_a, &mut buf[..5]).expect("rd a");
    assert_eq!(&buf[..5], b"ALPHA");
    c0.read_ram(p_stale_main, &mut buf).expect("rd stale main");
    assert_eq!(&buf, &[0u8; 6]);
    c0.read_ram(p_stale_alt, &mut buf).expect("rd stale alt");
    assert_eq!(&buf, &[0u8; 6]);
    c0.read_ram(p_alt + 4090, &mut buf).expect("rd alt");
    assert_eq!(&buf, b"OMEGA!");
}

#[test]
fn world_snapshot_user_node_preserves_zero_and_mixed_perm_pages() {
    let dec = ToyDecoder::new(ArchId::Aarch64, true);
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let space = emu.isa_info().default_space;
    emu.mmu_mut()
        .map_range(
            Address::new(space, BASE_RAM),
            64 * TEST_PAGE_SIZE,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map user ram");
    emu.mmu_mut()
        .write_phys_raw(Address::new(space, BASE_RAM + 2 * TEST_PAGE_SIZE), b"USER!")
        .expect("write user page");
    // Create a mixed-permission page (first 64 bytes read-only, rest RW).
    emu.mmu_mut()
        .protect_range(
            Address::new(space, BASE_RAM + 5 * TEST_PAGE_SIZE),
            64,
            PagePerm::R | PagePerm::INIT,
        )
        .expect("protect subpage");

    let node = UserProcessChipNode::new(ChipId(7), "u0", emu);
    let mut world = WorldRuntime::new();
    world.add_user_node("u0", node).expect("add user node");
    world.stop_world();

    let digest = world.state_digest();
    let snap = world.snapshot().expect("snapshot world");
    let wire = snap.to_bytes().expect("to_bytes");

    world
        .user_node_mut("u0")
        .expect("u0")
        .emu_mut()
        .mmu_mut()
        .write_phys_raw(Address::new(space, BASE_RAM + 2 * TEST_PAGE_SIZE), b"XXXXX")
        .expect("mutate user page");
    assert_ne!(world.state_digest(), digest);

    let decoded = WorldSnapshot::from_bytes(&wire).expect("from_bytes");
    world.restore(&decoded).expect("restore wire");
    assert_eq!(world.state_digest(), digest);

    // Mixed-permission page still rejects writes into the protected 64-byte prefix.
    let write_ro = world
        .user_node_mut("u0")
        .expect("u0")
        .emu_mut()
        .mmu_mut()
        .write_bytes(Address::new(space, BASE_RAM + 5 * TEST_PAGE_SIZE), b"Z");
    assert!(write_ro.is_err(), "ro prefix must remain read-only");
}

#[test]
fn fast_core_snapshot_reuses_epoch_only_when_memory_unchanged() {
    let mut chip = make_chip(0, "cpu0", 16 * TEST_PAGE_SIZE);
    let info = chip.emu().isa_info().clone();
    chip.load_phys(BASE_RAM, b"BASE").expect("seed base");
    chip.emu_mut()
        .cpu_mut()
        .set_reg(&info, "x0", 11)
        .expect("set x0");

    let s1 = chip.capture_fast_core_snapshot(false).expect("s1");
    // Only CPU register changes, no guest RAM write -> shares active dirty-log epoch.
    chip.emu_mut()
        .cpu_mut()
        .set_reg(&info, "x0", 22)
        .expect("set x0");
    let s2 = chip.capture_fast_core_snapshot(false).expect("s2");

    // Mutate one page and restore s1: must take O(dirty_pages) fast path (pages_restored == 1).
    chip.load_phys(BASE_RAM, b"DIRT").expect("dirty 1");
    let rep1 = chip
        .restore_fast_core_snapshot_report(&s1)
        .expect("restore s1");
    assert_eq!(rep1.pages_restored, 1);
    assert!(!rep1.touched_code_page);
    assert_eq!(chip.emu().cpu().get_reg(&info, "x0").expect("x0"), 11);

    // Back-to-back capture right after restore must keep s2's baseline epoch valid too.
    let _s3 = chip.capture_fast_core_snapshot(false).expect("s3");
    chip.load_phys(BASE_RAM, b"DIR2").expect("dirty 2");
    let rep2 = chip
        .restore_fast_core_snapshot_report(&s2)
        .expect("restore s2");
    assert_eq!(rep2.pages_restored, 1);
    assert_eq!(chip.emu().cpu().get_reg(&info, "x0").expect("x0"), 22);
    let mut buf = [0u8; 4];
    chip.read_ram(BASE_RAM, &mut buf).expect("rd");
    assert_eq!(&buf, b"BASE");

    // Once guest RAM diverges between captures, a fresh epoch is allocated and both restore cleanly.
    chip.load_phys(BASE_RAM, b"DIVG").expect("diverge");
    let s_div = chip.capture_fast_core_snapshot(false).expect("s_div");
    chip.load_phys(BASE_RAM, b"LATE").expect("late");
    let _r_back = chip
        .restore_fast_core_snapshot_report(&s1)
        .expect("restore s1 fallback");
    chip.read_ram(BASE_RAM, &mut buf).expect("rd");
    assert_eq!(&buf, b"BASE");
    let _r_div = chip
        .restore_fast_core_snapshot_report(&s_div)
        .expect("restore s_div fallback");
    chip.read_ram(BASE_RAM, &mut buf).expect("rd");
    assert_eq!(&buf, b"DIVG");

    // Full CoW restore invalidates fast epoch cleanly.
    let full = chip.snapshot().expect("full");
    chip.load_phys(BASE_RAM, b"TEMP").expect("temp");
    chip.restore(&full).expect("restore full");
    let _r_s1 = chip.restore_fast_core_snapshot(&s1).expect("restore s1");
    chip.read_ram(BASE_RAM, &mut buf).expect("rd");
    assert_eq!(&buf, b"BASE");
}

#[test]
fn world_spec_from_toml_matches_json_across_rich_schema_and_rejects_bad_types() {
    let toml_text = r#"
quantum_ps = 250000
prng_seed = 42
stopped = true

[[machines]]
name = "soc0"
firewall_policy = "DefaultDeny"

[[machines.chips]]
id = 0
name = "ap0"
isa = "AARCH64:LE:64:v8A"
clock_hz = 200000000
pc = 0x40000000
virtio_net_base = 0x0a000000
virtio_net_irq = 16
virtio_net_mac = [2, 0, 0, 0, 0, 9]

[[machines.chips.ram]]
base = 0x40000000
size = 0x100000

[[machines.firewall_rules]]
name = "allow-dram"
start = 0x40000000
size = 0x100000
action = "Allow"
allowed_states = ["NonSecure"]
allowed_vmids = [1, 2]
min_priv_level = 0
max_priv_level = 1

[[machines.iommus]]
name = "smmu0"
kind = "smmuv3"
max_stream_id = 64

[[switches]]
name = "sw0"
link_delay_ps = 500

[[net_links]]
switch = "sw0"
port = 1
promiscuous = true

[net_links.endpoint.MachineVirtioNet]
machine = "soc0"
chip = 0
mmio_base = 0x0a000000

[net_links.profile]
latency_ps = 100
jitter_ps = 10
drop_bps = 25
corrupt_bps = 5
duplicate_bps = 1
partitioned = false
vlan_id = 12
"#;
    let from_toml = WorldSpec::from_toml(toml_text).expect("parse toml");
    assert_eq!(from_toml.quantum_ps, 250_000);
    assert_eq!(from_toml.prng_seed, 42);
    assert!(from_toml.stopped);
    assert_eq!(from_toml.machines.len(), 1);
    assert_eq!(
        from_toml.machines[0].firewall_policy,
        Some(FirewallPolicy::DefaultDeny)
    );
    assert_eq!(
        from_toml.machines[0].firewall_rules[0].action,
        FirewallAction::Allow
    );
    assert_eq!(from_toml.net_links[0].profile.vlan_id, Some(12));

    let json = from_toml.to_json().expect("to_json");
    let from_json = WorldSpec::from_json(&json).expect("from_json");
    assert_eq!(from_toml, from_json);

    let via_auto = WorldSpec::from_str_auto(toml_text).expect("from_str_auto");
    assert_eq!(via_auto, from_toml);

    for bad in [
        "quantum_ps = \"not-a-number\"\n",
        "quantum_ps = -5\n",
        "quantum_ps = nan\n",
        "quantum_ps = inf\n",
        "quantum_ps = -inf\n",
        "quantum_ps = 2026-01-01\n",
        "not valid toml = [\n",
        // Optional fields must reject TOML non-finite floats rather than silently turning into None.
        "[[machines]]\nname = \"m0\"\nfirewall_policy = nan\n",
        "[[machines]]\nname = \"m0\"\nfirewall_policy = inf\n",
        "[[machines]]\nname = \"m0\"\nboard = -inf\n",
        "[[machines]]\nname = \"m0\"\nram_size = nan\n",
        "[[machines]]\nname = \"m0\"\n[[machines.chips]]\nid = 0\nname = \"c0\"\nisa = \"x\"\npc = nan\n",
        "[[machines]]\nname = \"m0\"\n[[machines.firewall_rules]]\nname = \"r0\"\nallowed_vmids = nan\n",
        "[[machines]]\nname = \"m0\"\n[[machines.firewall_rules]]\nname = \"r0\"\nallowed_stream_ids = inf\n",
        "[[net_links]]\nswitch = \"sw0\"\nendpoint.UserNode.node = \"u0\"\nprofile.vlan_id = nan\n",
        // Struct-position TOML datetimes must fail closed rather than decoding as Default.
        "machines = [2026-01-01]\n",
        "machines = [2026-01-01T12:00:00Z]\n",
        "[[machines]]\nname = \"m0\"\nfirewall_rules = [2026-01-01]\n",
        "[[net_links]]\nswitch = \"sw0\"\nendpoint.UserNode.node = \"u0\"\nprofile = 2026-01-01\n",
    ] {
        let err = match WorldSpec::from_toml(bad) {
            Err(err) => err.to_string(),
            Ok(parsed) => panic!("expected TOML error for: {bad} (got {parsed:?})"),
        };
        assert!(err.contains("world TOML:"), "unexpected error: {err}");
    }

    // 64-bit signed integers above 2^53 must preserve exact precision (no f64 rounding).
    let hi_int_toml = r#"
quantum_ps = 9223372036854775806
prng_seed = 9007199254740993

[[machines]]
name = "m64"

[[machines.chips]]
id = 0
name = "c0"
isa = "AARCH64:LE:64:v8A"
pc = 0x7fff_ffff_ffff_f000

[[net_links]]
switch = "sw0"
endpoint.UserNode.node = "u0"
profile.latency_ps = 9007199254740995
"#;
    let hi = WorldSpec::from_toml(hi_int_toml).expect("parse >2^53 ints");
    assert_eq!(hi.quantum_ps, 9_223_372_036_854_775_806);
    assert_eq!(hi.prng_seed, 9_007_199_254_740_993);
    assert_eq!(hi.machines[0].chips[0].pc, Some(0x7fff_ffff_ffff_f000));
    assert_eq!(hi.net_links[0].profile.latency_ps, 9_007_199_254_740_995);
    assert_eq!(
        hi,
        WorldSpec::from_json(&hi.to_json().expect("to_json")).expect("from_json")
    );
}

fn write_uart_bytes<P: Peripheral>(dev: &mut P, data: &[u8]) {
    let txn = BusTxn::cpu(
        ChipId(0),
        0,
        1,
        AccessKind::Write,
        SecurityState::NonSecure,
        1,
    );
    for &b in data {
        dev.write(0, &txn, &[b]).expect("write tx byte");
    }
}

#[test]
fn uart_drain_bounded_preserves_unread_bytes_across_peripherals_and_world() {
    // Direct Pl011Uart & Uart16550 & VirtioConsole bounded drains.
    let mut pl = Pl011Uart::new("pl011", None);
    write_uart_bytes(&mut pl, b"ABCDEF");
    assert_eq!(pl.take_tx_up_to(0), b"");
    assert_eq!(pl.tx_bytes(), b"ABCDEF");
    assert_eq!(pl.take_tx_up_to(2), b"AB");
    assert_eq!(pl.take_tx_up_to(3), b"CDE");
    assert_eq!(pl.take_tx_up_to(10), b"F");
    assert_eq!(pl.take_tx_up_to(4), b"");

    let mut ns = Uart16550::new("ns16550", None);
    write_uart_bytes(&mut ns, b"12345");
    assert_eq!(ns.take_tx_up_to(2), b"12");
    assert_eq!(ns.take_tx_up_to(3), b"345");
    assert!(ns.tx_bytes().is_empty());

    let mut vcon = VirtioConsole::new();
    assert_eq!(vcon.take_tx_up_to(0), b"");
    assert_eq!(vcon.take_tx_up_to(8), b"");

    // Multi-UART ordering on Chip / Machine / WorldRuntime: COM1, then ascending bus bases.
    let mut chip = make_chip(0, "c0", SMALL_WINDOW);
    let iop = Arc::new(Mutex::new(IoPortRouter::new()));
    write_uart_bytes(&mut iop.lock().expect("iop").com1, b"COM!");
    chip.set_io_ports(Some(Arc::clone(&iop)));

    let mut u_lo = Pl011Uart::new("u_lo", None);
    write_uart_bytes(&mut u_lo, b"PL11");
    chip.map_peripheral(0x0900_0000, Box::new(u_lo))
        .expect("map pl011");

    let mut u_hi = Uart16550::new("u_hi", None);
    write_uart_bytes(&mut u_hi, b"1650");
    chip.map_peripheral(0x1000_0000 - 0x2000, Box::new(u_hi))
        .expect("map 16550");

    let mut machine = Machine::new();
    machine.add_chip(chip).expect("add chip");
    let mut world = WorldRuntime::new();
    world.add_machine("m0", machine).expect("add machine");

    assert_eq!(world.pending_uart_tx_len("m0", ChipId(0)).expect("len"), 12);
    assert_eq!(
        world
            .drain_uart_tx_bounded("m0", ChipId(0), 0)
            .expect("drain 0"),
        b""
    );
    assert_eq!(world.pending_uart_tx_len("m0", ChipId(0)).expect("len"), 12);

    // Partial drain from COM1 leaves the rest of COM1 and both MMIO UARTs intact.
    assert_eq!(
        world
            .drain_uart_tx_bounded("m0", ChipId(0), 3)
            .expect("drain 3"),
        b"COM"
    );
    assert_eq!(world.pending_uart_tx_len("m0", ChipId(0)).expect("len"), 9);

    // Spanning COM1 -> PL011 -> Uart16550 stops cleanly at 6 bytes.
    assert_eq!(
        world
            .drain_uart_tx_bounded("m0", ChipId(0), 6)
            .expect("drain 6"),
        b"!PL111"
    );
    assert_eq!(world.pending_uart_tx_len("m0", ChipId(0)).expect("len"), 3);

    // Remaining tail drains cleanly when limit exceeds pending bytes.
    assert_eq!(
        world
            .drain_uart_tx_bounded("m0", ChipId(0), 64)
            .expect("drain tail"),
        b"650"
    );
    assert_eq!(world.pending_uart_tx_len("m0", ChipId(0)).expect("len"), 0);
    assert!(
        world
            .drain_uart_tx_bounded("missing", ChipId(0), 4)
            .is_err()
    );
    assert!(world.pending_uart_tx_len("m0", ChipId(99)).is_err());
}

#[test]
fn snapshot_v4_non_zero_scan_skips_protected_zeros_and_clears_stale_on_apply() {
    let mut machine = Machine::new();
    let mut chip = make_chip(0, "c0", 16 * 1024 * 1024);
    let p_ro_zero = BASE_RAM + 4 * TEST_PAGE_SIZE;
    let p_data = BASE_RAM + 2_049 * TEST_PAGE_SIZE;
    chip.emu_mut()
        .mmu_mut()
        .protect_range(
            Address::new(RAM, p_ro_zero),
            TEST_PAGE_SIZE,
            PagePerm::R | PagePerm::INIT,
        )
        .expect("protect zero page");
    chip.load_phys(p_data, b"KEEP").expect("seed data");
    machine.add_chip(chip).expect("add chip");

    let snap = SnapshotV4::capture(&mut machine).expect("capture");
    assert_eq!(snap.pages.len(), 1);
    assert_eq!(snap.pages[0].pfn, p_data >> 12);
    let wire = snap.to_bytes().expect("to_bytes");

    let p_stale = BASE_RAM + 3_000 * TEST_PAGE_SIZE;
    machine
        .chip_mut(ChipId(0))
        .expect("c0")
        .load_phys(p_stale, b"STALE")
        .expect("dirty stale");
    SnapshotV4::from_bytes(&wire)
        .expect("from_bytes")
        .apply_to(&mut machine)
        .expect("apply");

    let c0 = machine.chip_mut(ChipId(0)).expect("c0");
    let mut buf = [0u8; 5];
    c0.read_ram(p_stale, &mut buf).expect("rd stale");
    assert_eq!(&buf, &[0u8; 5]);
    c0.read_ram(p_data, &mut buf[..4]).expect("rd data");
    assert_eq!(&buf[..4], b"KEEP");
}

#[test]
fn chip_translator_single_lock_paging_tokens_and_enabled_flags() {
    let x86 = Arc::new(Mutex::new(X86Paging::new(0x1000)));
    let tx = ChipTranslator::from_x86(Arc::clone(&x86));
    assert!(tx.is_enabled());
    let t0 = tx.paging_token();
    x86.lock().expect("x86").cr0 &= !(1u64 << 31);
    assert!(!tx.is_enabled());
    assert_ne!(tx.paging_token(), t0);
    x86.lock().expect("x86").cr0 |= 1u64 << 31;
    assert!(tx.is_enabled());
    assert_eq!(tx.paging_token(), t0);
    assert_eq!(tx.paging_token(), tx.code_paging_token());

    let a64 = Arc::new(Mutex::new(Aarch64Vmsa::new()));
    let ta = ChipTranslator::from_aarch64(Arc::clone(&a64));
    assert!(!ta.is_enabled());
    a64.lock().expect("a64").s2_enabled = true;
    assert!(ta.is_enabled());

    let rv = Arc::new(Mutex::new(RiscvSv::new(0)));
    let trv = ChipTranslator::from_riscv(Arc::clone(&rv));
    assert!(!trv.is_enabled());
    {
        let mut g = rv.lock().expect("rv");
        g.satp = 8u64 << 60;
        g.sum = false;
    }
    assert!(trv.is_enabled());
    let rv_tok = trv.paging_token();
    let rv_code = trv.code_paging_token();
    rv.lock().expect("rv").sum = true;
    assert_ne!(trv.paging_token(), rv_tok);
    assert_eq!(trv.code_paging_token(), rv_code);

    let arm = Arc::new(Mutex::new(Armv7Mmu::new()));
    let tarm = ChipTranslator::from_armv7(Arc::clone(&arm));
    assert!(!tarm.is_enabled());
    arm.lock().expect("arm").sctlr |= 1;
    assert!(tarm.is_enabled());

    let lpae = Arc::new(Mutex::new(Armv7LpaeMmu::new()));
    let tl = ChipTranslator::from_armv7_lpae(Arc::clone(&lpae));
    assert!(!tl.is_enabled());
    {
        let mut g = lpae.lock().expect("lpae");
        g.sctlr |= 1;
        g.ttbcr |= 1 << 31;
    }
    assert!(tl.is_enabled());
}
