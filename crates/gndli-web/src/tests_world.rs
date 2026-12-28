//! Unit and integration tests for in-browser [`crate::world::WebWorldState`] RPC handlers.

#![forbid(unsafe_code)]

use gndli_core::ArchId;
use serde_json::{Value, json};

use crate::Workbench;
use crate::tests::{TINY_SLASPEC, call};
use crate::world::MAX_WORLD_BOOKMARKS;

fn call_bin(wb: &mut Workbench, op: &str, params: Value, bin: &[u8]) -> Value {
    let req = json!({ "op": op, "params": params }).to_string();
    serde_json::from_str(&wb.dispatch_json_with_bin(&req, Some(bin))).expect("valid json")
}

#[test]
fn world_lifecycle_empty_spec_and_bookmarks_cap() {
    let mut wb = Workbench::new();
    let idle = call(&mut wb, "world_status", json!({}));
    assert_eq!(idle["ok"], true, "{idle}");
    assert_eq!(idle["data"]["active"], false);

    // Operations fail cleanly with NoWorld before creation.
    let no_world = call(&mut wb, "world_start", json!({}));
    assert_eq!(no_world["ok"], false);

    // Create minimal empty world via JSON spec (no ISA required).
    let created = call(
        &mut wb,
        "world_from_spec",
        json!({ "spec": { "quantum_ps": 1000, "stopped": true } }),
    );
    assert_eq!(created["ok"], true, "{created}");
    assert_eq!(created["data"]["active"], true);
    assert_eq!(created["data"]["status"]["stopped"], true);

    // Start, stop, step, reset.
    let started = call(&mut wb, "world_start", json!({}));
    assert_eq!(started["ok"], true, "{started}");
    assert_eq!(started["data"]["stopped"], false);
    let stopped = call(&mut wb, "world_stop", json!({}));
    assert_eq!(stopped["ok"], true, "{stopped}");
    assert_eq!(stopped["data"]["stopped"], true);

    // Snapshot & export/import round-trip.
    let snap = call(&mut wb, "world_snapshot", json!({ "name": "s0" }));
    assert_eq!(snap["ok"], true, "{snap}");
    let exp = call(&mut wb, "world_snapshot_export", json!({ "name": "s0" }));
    assert_eq!(exp["ok"], true, "{exp}");
    let blob = wb.take_pending_blob().expect("staged snapshot blob");
    assert!(!blob.is_empty());

    let imp = call_bin(
        &mut wb,
        "world_snapshot_import",
        json!({ "name": "s0_copy" }),
        &blob,
    );
    assert_eq!(imp["ok"], true, "{imp}");
    let restored = call(&mut wb, "world_restore", json!({ "name": "s0_copy" }));
    assert_eq!(restored["ok"], true, "{restored}");

    // Overwriting existing bookmark succeeds; filling past MAX_WORLD_BOOKMARKS is rejected.
    let overwrite = call(&mut wb, "world_snapshot", json!({ "name": "s0" }));
    assert_eq!(overwrite["ok"], true, "{overwrite}");
    for i in 2..MAX_WORLD_BOOKMARKS {
        let r = call(
            &mut wb,
            "world_snapshot",
            json!({ "name": format!("s{i}") }),
        );
        assert_eq!(r["ok"], true, "failed at bookmark {i}: {r}");
    }
    let overflow = call(&mut wb, "world_snapshot", json!({ "name": "overflow" }));
    assert_eq!(overflow["ok"], false, "expected cap rejection: {overflow}");

    let list = call(&mut wb, "world_list_snapshots", json!({}));
    assert_eq!(list["data"]["total"], MAX_WORLD_BOOKMARKS);

    // Destroy clears bookmarks and deactivates world.
    let destroyed = call(&mut wb, "world_destroy", json!({}));
    assert_eq!(destroyed["ok"], true);
    assert_eq!(
        call(&mut wb, "world_status", json!({}))["data"]["active"],
        false
    );
    assert_eq!(
        call(&mut wb, "world_list_snapshots", json!({}))["data"]["total"],
        0
    );
}

#[test]
fn world_from_spec_toml_and_error_paths() {
    let mut wb = Workbench::new();
    let created = call(
        &mut wb,
        "world_from_spec",
        json!({ "toml": "quantum_ps = 2000\nstopped = true\n" }),
    );
    assert_eq!(created["ok"], true, "{created}");
    assert_eq!(created["data"]["status"]["quantum_ps"], 2000);

    let missing_spec = call(&mut wb, "world_from_spec", json!({}));
    assert_eq!(missing_spec["ok"], false);

    let empty_import = call_bin(
        &mut wb,
        "world_snapshot_import",
        json!({ "name": "bad" }),
        &[],
    );
    assert_eq!(empty_import["ok"], false);

    let corrupt_import = call_bin(
        &mut wb,
        "world_snapshot_import",
        json!({ "name": "bad" }),
        b"not-a-valid-snapshot",
    );
    assert_eq!(corrupt_import["ok"], false);

    let reset = call(&mut wb, "world_reset", json!({}));
    assert_eq!(reset["ok"], true, "{reset}");
}

fn load_both_tiny_isas(wb: &mut Workbench) {
    wb.load_isa_slaspec_named(
        "tiny_rv64.slaspec",
        TINY_SLASPEC,
        Some(ArchId::Riscv64),
        Some("RISCV:LE:64:default"),
    )
    .expect("load rv64 tiny isa");
    wb.load_isa_slaspec_named(
        "tiny_a64.slaspec",
        TINY_SLASPEC,
        Some(ArchId::Aarch64),
        Some("AARCH64:LE:64:v8A"),
    )
    .expect("load a64 tiny isa");
}

#[test]
fn world_presets_control_snapshots_and_links() {
    let mut wb = Workbench::new();
    load_both_tiny_isas(&mut wb);

    // 1. 2-Core Shared-RAM SMP preset: isolated step, pause/resume, chip/cluster/machine snaps.
    let smp_spec = json!({
        "quantum_ps": 1_000_000,
        "stopped": true,
        "machines": [{
            "name": "smp0",
            "chips": [
                { "id": 0, "name": "cpu0", "isa": "RISCV:LE:64:default", "pc": 0x8000_0000u64 },
                { "id": 1, "name": "cpu1", "isa": "RISCV:LE:64:default", "pc": 0x8000_0000u64 }
            ],
            "shared_ram": [{ "name": "dram", "size": 65_536 }],
            "clusters": [{
                "name": "cluster0",
                "kind": "homogeneous_smp",
                "chips": [0, 1],
                "shared_ram": [{ "name": "dram", "base": 0x8000_0000u64 }]
            }]
        }]
    });
    let r = call(&mut wb, "world_from_spec", json!({ "spec": smp_spec }));
    assert_eq!(r["ok"], true, "{r}");

    // Load 4 `inc_r0` bytes (0x01) at 0x8000_0000 via raw binary ABI.
    let ld = call_bin(
        &mut wb,
        "world_load_chip_image",
        json!({ "machine": "smp0", "chip": 0, "load_addr": "0x80000000", "set_pc": true }),
        &[0x01, 0x01, 0x01, 0x01],
    );
    assert_eq!(ld["ok"], true, "{ld}");
    assert_eq!(ld["data"]["bytes"], 4);

    assert_eq!(
        call(
            &mut wb,
            "world_snapshot_chip",
            json!({ "name": "c0", "machine": "smp0", "chip": 0 })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_snapshot_cluster",
            json!({ "name": "cl0", "machine": "smp0", "cluster": "cluster0" })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_snapshot_machine",
            json!({ "name": "m0", "machine": "smp0" })
        )["ok"],
        true
    );

    // Step only cpu0 by 2 instructions; cpu1 stays at pc 0x8000_0000 (icount 0).
    let st = call(
        &mut wb,
        "world_step_chip",
        json!({ "machine": "smp0", "chip": "cpu0", "insns": 2 }),
    );
    assert_eq!(st["ok"], true, "{st}");
    let chips = st["data"]["status"]["machines"][0]["chips"]
        .as_array()
        .expect("chips");
    assert_eq!(chips[0]["icount"], 2);
    assert_eq!(chips[1]["icount"], 0);

    // Pause/resume chip, cluster, machine.
    assert_eq!(
        call(
            &mut wb,
            "world_pause_chip",
            json!({ "machine": "smp0", "chip": 1 })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_resume_chip",
            json!({ "machine": "smp0", "chip": 1 })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_pause_cluster",
            json!({ "machine": "smp0", "cluster": "cluster0" })
        )["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_resume_cluster",
            json!({ "machine": "smp0", "cluster": "cluster0" })
        )["ok"],
        true
    );
    assert_eq!(
        call(&mut wb, "world_pause_machine", json!({ "machine": "smp0" }))["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_resume_machine",
            json!({ "machine": "smp0" })
        )["ok"],
        true
    );

    // Restore chip 0 -> icount returns to 0.
    let rc = call(&mut wb, "world_restore_chip", json!({ "name": "c0" }));
    assert_eq!(rc["ok"], true, "{rc}");
    assert_eq!(rc["data"]["status"]["machines"][0]["chips"][0]["icount"], 0);
    assert_eq!(
        call(&mut wb, "world_restore_cluster", json!({ "name": "cl0" }))["ok"],
        true
    );
    assert_eq!(
        call(&mut wb, "world_restore_machine", json!({ "name": "m0" }))["ok"],
        true
    );

    // Stopped world run_quanta does not advance time; step_world does.
    let rq = call(&mut wb, "world_run_quanta", json!({ "quanta": 3 }));
    assert_eq!(rq["ok"], true, "{rq}");
    assert_eq!(rq["data"]["exit"], "stopped");
    assert_eq!(
        call(&mut wb, "world_step_world", json!({ "quanta": 1 }))["ok"],
        true
    );
    assert_eq!(
        call(
            &mut wb,
            "world_step_machine",
            json!({ "machine": "smp0", "quanta": 1 })
        )["ok"],
        true
    );

    // 2. Dual-Chip AP + Coprocessor preset (heterogeneous ISA pool resolution).
    let dual_spec = json!({
        "quantum_ps": 1_000_000,
        "stopped": true,
        "machines": [{
            "name": "soc0",
            "board": "dual_chip_soc",
            "ram_size": 2 * 1024 * 1024,
            "clusters": [{ "name": "hetero0", "kind": "heterogeneous", "chips": [0, 1] }]
        }],
        "null_modems": [{
            "name": "uart-link",
            "a": { "machine": "soc0", "chip": 0 },
            "b": { "machine": "soc0", "chip": 1 }
        }]
    });
    let dr = call(&mut wb, "world_from_spec", json!({ "spec": dual_spec }));
    assert_eq!(dr["ok"], true, "{dr}");
    assert_eq!(
        dr["data"]["status"]["machines"][0]["chips"]
            .as_array()
            .expect("chips")
            .len(),
        2
    );

    // 3. Client <-> Switch <-> Server preset: link profile, serial, frame.
    let net_spec = json!({
        "quantum_ps": 1_000_000,
        "stopped": true,
        "machines": [
            { "name": "client", "board": "riscv64_virt", "ram_size": 2 * 1024 * 1024, "virtio_net": true, "virtio_net_mac": [2, 0, 0, 0, 0, 1] },
            { "name": "server", "board": "riscv64_virt", "ram_size": 2 * 1024 * 1024, "virtio_net": true, "virtio_net_mac": [2, 0, 0, 0, 0, 2] }
        ],
        "switches": [{ "name": "sw0" }],
        "net_links": [
            { "switch": "sw0", "port": 0, "endpoint": { "MachineVirtioNet": { "machine": "client", "chip": 0, "mmio_base": 0x1000_4000u64 } }, "profile": { "latency_ps": 0, "drop_bps": 0, "corrupt_bps": 0, "partitioned": false } },
            { "switch": "sw0", "port": 1, "endpoint": { "MachineVirtioNet": { "machine": "server", "chip": 0, "mmio_base": 0x1000_4000u64 } }, "profile": { "latency_ps": 0, "drop_bps": 0, "corrupt_bps": 0, "partitioned": false } }
        ]
    });
    let nr = call(&mut wb, "world_from_spec", json!({ "spec": net_spec }));
    assert_eq!(nr["ok"], true, "{nr}");

    let lp = call(
        &mut wb,
        "world_set_link_profile",
        json!({ "switch": "sw0", "port": 0, "latency_ps": 5000, "drop_bps": 250, "corrupt_bps": 10, "partitioned": true, "vlan_id": 42 }),
    );
    assert_eq!(lp["ok"], true, "{lp}");
    let p0 = &lp["data"]["status"]["net_links"][0]["profile"];
    assert_eq!(p0["partitioned"], true);
    assert_eq!(p0["drop_bps"], 250);
    assert_eq!(p0["latency_ps"], 5000);
    assert_eq!(p0["vlan_id"], 42);

    // Explicit `vlan_id: null` clears VLAN while preserving other fields.
    let lp_clear = call(
        &mut wb,
        "world_set_link_profile",
        json!({ "switch": "sw0", "port": 0, "vlan_id": null }),
    );
    assert_eq!(lp_clear["ok"], true, "{lp_clear}");
    let p0_cleared = &lp_clear["data"]["status"]["net_links"][0]["profile"];
    assert!(p0_cleared["vlan_id"].is_null());
    assert_eq!(p0_cleared["drop_bps"], 250);

    let sw = call(
        &mut wb,
        "world_serial_write",
        json!({ "machine": "client", "chip": 0, "text": "ok" }),
    );
    assert_eq!(sw["ok"], true, "{sw}");
    let sd = call(
        &mut wb,
        "world_serial_drain",
        json!({ "machine": "client", "chip": 0 }),
    );
    assert_eq!(sd["ok"], true, "{sd}");
    let fr = call(
        &mut wb,
        "world_frame",
        json!({ "machine": "client", "chip": 0 }),
    );
    assert_eq!(fr["ok"], true, "{fr}");
    assert_eq!(fr["data"]["frame_ready"], false);
}
