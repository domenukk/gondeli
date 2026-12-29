# Full-World SoC IOMMU, Bus Firewall, and Trust-Boundary Architecture

Status: **Complete (8/8 `[x]`)**. Core tracks (`W-FW1`–`W-FW4`, `W-FW5a`,
`W-FW6a`) shipped in `4033682` (hardened in `b187727`, `8ce12fc`, `9767877`,
`efd4d83`); the final two tracks (`W-FW5b` binary policy-table loaders and
`W-FW6b` `genter`/`gexit` trap wiring) were implemented cleanly in
`firewall_loaders.rs` and `chip_traps_a64/mod.rs`.

## 1. Goal

Enable `gndli-system` to model bidirectional AP-to-coprocessor and
coprocessor-to-DRAM/MMIO access checks across full multi-chip `Machine` and
multi-machine `WorldRuntime` topologies, matching modern mobile SoCs:

- **Apple Silicon:** `DART`, `SART`, `UAT`, `AMCC` DMA firewall, `CTRR`, and
  `GXF`/`GL2` (`SPTM`) MMIO write-locking.
- **ARM / Android baseline:** `ARM SMMUv3` (Stage-1/Stage-2/Nested), `TZASC`,
  `TZPC`, `pKVM` (EL2), and `ARMv9 RME` `GPT` (Granule Protection Table).
- **Pixel / Tensor:** `SysMMU` + `S2MPU` + `SSMT` (Exynos-derived) and
  `SMMUv3` + `MFW` + `RFW` + `TZASC` + `RMP` (custom gSoC).
- **Qualcomm / Snapdragon:** `SMMUv2/v3` (`QSMMU`), `XPU` (MPU/APU/RPU), and
  `VMIDMT`, gated by `EL2` hypervisor (`hyp_assign_table`) and `EL3`/`TZ`.
- **MediaTek:** `M4U`/`SMMU`, `EMI MPU`, and `DevAPC`.

All components stay `#![forbid(unsafe_code)]`, `wasm32`-clean, deterministic
(`BTreeMap`/`VecDeque`), `postcard`-snapshotable, and report honest
`ExecutionFidelity`.

## 2. Shipped Architecture & Remaining Gaps

- **Shipped (`W-FW1`–`W-FW4`, plus core `W-FW5`/`W-FW6`):**
  - `trust.rs` / `bus.rs`: Privilege-aware, mutable, sticky-locked `BusFirewall`
    (`min_priv_level`/`max_priv_level`, `GuardedLevel` on `BusTxn`,
    `upsert_rule`/`remove_rule`, `VecDeque` audit log, `SharedFabricFirewall`).
  - `iommu_extra.rs` / `iommu_walk.rs` / `iommu.rs` / `iommu_ext.rs`: Unified
    `SharedIommu`, `SartFilter`, `UatIommu`, `S2Mpu`, `SmmuV3` guest-RAM
    `STRTAB`/`STE`/`CD` + ring helpers, `SmmuSecureBank` (`S_CR0` /
    `s_strtab_base`), shared MMIO write-privilege gate (`locked_el2`,
    `locked_secure`), and full IOMMU reset in `Machine::reset`.
  - `firewall_ip.rs` / `chip_fw.rs`: `RmeGpt`, `FirewalledPhysMem`,
    `IommuPhysMem`, `RegionFirewallPeriph`, `RegisterFirewallPeriph` (sticky
    lock bits), RAM carveout watchpoints, and `VirtioDmaConfig` DMA gating.
  - `mmu/a64_guarded.rs`: Opt-in `Aarch64GuardedExt` (`GL0..GL2`, sticky lock,
    16-entry permission-remap table, locked RO ranges, EL0 capability umask).
  - `machine_cluster.rs` / `world/links.rs` / `world/bridge.rs` / `machine.rs`:
    `PeerBusBridge`, `WorldDmaLink`, distributed TCP/Unix peer bridge, and
    `WorldTaintTracker` propagation to chips and `FirewalledPhysMem`.
  - `firewall_loaders.rs`: Clean-room, fail-closed FDT v17 (`reserved-memory` /
    `mem-co` / `opaque_mem_co` / `reg`) and ELF64 `ac_config` v1 policy-table
    parsers (`parse_fdt_firewall_rules`, `parse_elf64_ac_config_rules`,
    `load_fdt_firewall_into`, `load_elf64_ac_config_into`,
    `load_rules_into_firewall`).
  - `chip_traps_a64/mod.rs`: `A64_INSN_GENTER` (`0x0020_1fe0`) and
    `A64_INSN_GEXIT` (`0x0020_1fe1`) interception in `try_deliver_a64_sync`
    routed into `Aarch64GuardedExt` (rejecting `EL0`, disabled extensions, zero
    vectors, and unguarded `gexit` back to `UND` / `DecodeError`).
  - Regression suites: `w8_fw_iommu_buses.rs`, `w8_carveout_guarded_snap.rs`,
    `w8_polish_sys.rs`, `w8_smp_world.rs`, and
    `w14_fw_loaders_and_guarded_traps.rs`.

## 3. Ordered TODO Tracks

- [x] **W-FW1 — Privilege-aware, mutable, fast `BusFirewall`** (`trust.rs`, `bus.rs`, `4033682`).
- [x] **W-FW2 — Unified `SharedIommu` & DMA-path enforcement** (`iommu_extra.rs`, `machine.rs`, `chip_fw.rs`, `4033682` / `b187727`).
- [x] **W-FW3 — Protected CPU RAM carveouts** (`chip_fw.rs`, `9767877` / `8ce12fc`).
- [x] **W-FW4 — Guest-RAM walks, Secure bank & MMIO privilege gates** (`iommu_walk.rs`, `iommu.rs`, `iommu_ext.rs`, `iommu_extra.rs`, `4033682`).
- [x] **W-FW5a — Dynamic register-backed firewalls & `RME GPT`** (`firewall_ip.rs`, `4033682`).
- [x] **W-FW5b — Vendor FDT / ELF `ac_config` policy-table loaders** (`firewall_loaders.rs`, `w14_fw_loaders_and_guarded_traps.rs`).
- [x] **W-FW6a — Full-world peer DMA, `Aarch64GuardedExt`, & auto-taint** (`machine_cluster.rs`, `world/links.rs`, `mmu/a64_guarded.rs`, `4033682`).
- [x] **W-FW6b — `genter`/`gexit` instruction trap wiring into `Aarch64GuardedExt`** (`chip_traps_a64/mod.rs`, `w14_fw_loaders_and_guarded_traps.rs`).

## 4. Verification Gates (For Remaining Items)

- `cargo fmt --all -- --check`
- `cargo clippy -p gndli-system --all-targets -- -D warnings`
- `cargo test -p gndli-system --offline -- --test-threads=2`
- `cargo check -p gndli-system --target wasm32-unknown-unknown --offline`
- `cargo check -p gndli-system --no-default-features --offline`
