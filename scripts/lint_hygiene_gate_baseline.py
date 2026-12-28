# SPDX-License-Identifier: MIT OR Apache-2.0
"""Gate P+ baseline: pre-existing unwired top-level `pub` items grandfathered by `lint_hygiene_gate.py`.

THIS LIST MAY ONLY SHRINK. Each entry is `(path, "Item1 Item2 ...")` for a top-level plain-`pub`
item with zero production callers (`crates/*/src/` outside tests; examples/, tests/, benches/ and
fuzz/ do not count) that is also unreachable from the wired items of its own file. These were
present when per-item checking landed (272 items, Wave 14). New unwired items must instead be
wired into a runtime entrypoint, narrowed (`pub(crate)` / `#[cfg(test)]`) or deleted, or carry
an explicit `// PUBLIC-SDK: <reason>` comment directly above the item or its attributes.

When an entry gets wired, marked, or removed, `lint_hygiene.py --gate-p-plus` prints a
"stale Gate P+ baseline entry" note naming it: delete that name (and the tuple once empty), or
run `python3 scripts/lint_hygiene_gate.py --prune-baseline` (it only ever removes entries).
`--strict-gate-baseline` turns those notes into violations. Entries stay sorted by path and
name; `python3 scripts/lint_hygiene_gate.py --dump-baseline` reprints the current findings in
this format (use it only to drop stale entries, never to add new ones).
"""

from __future__ import annotations

GATE_P_PLUS_BASELINE_BY_FILE: tuple[tuple[str, str], ...] = (
    ("crates/gndli-agent/src/budget/mod.rs", "encode_budgeted_envelope_typed"),
    ("crates/gndli-agent/src/ghidra_compat/mod.rs", "ghidra_compat_tool_definitions"),
    ("crates/gndli-agent/src/lua_bridge/mod.rs", "load_lua_peripheral_file"),
    ("crates/gndli-agent/src/mcp.rs", "MCP_PROTOCOL_VERSION"),
    (
        "crates/gndli-agent/src/mcp_v2/catalog.rs",
        "filtered_tool_definitions filtered_tool_definitions_with_policy tool_definitions "
        "v2_tool_definitions",
    ),
    (
        "crates/gndli-agent/src/mcp_v2/mod.rs",
        "V2_TOOL_NAMES tool_effect_for_name tool_provenance_for_name",
    ),
    ("crates/gndli-agent/src/rehost_run.rs", "empty_profile"),
    ("crates/gndli-agent/src/sanitize/mod.rs", "sanitize_json_str sanitize_json_value"),
    (
        "crates/gndli-agent/src/session_gate/mod.rs",
        "inspect_polyglot_bytes inspect_polyglot_bytes_dto",
    ),
    ("crates/gndli-agent/src/session_world/load.rs", "load_world_from_spec_str"),
    ("crates/gndli-agent/src/session_ws.rs", "WorkspaceSession"),
    ("crates/gndli-agent/src/vcs/diff.rs", "diff_revisions"),
    ("crates/gndli-agent/src/vcs/layout.rs", "SHARD_KINDS"),
    ("crates/gndli-agent/src/vcs/merge.rs", "json_value_to_toml"),
    ("crates/gndli-cli/src/commands.rs", "execute"),
    ("crates/gndli-cli/src/commands_sys.rs", "cmd_sys_with_hub"),
    ("crates/gndli-cli/src/drcov.rs", "DRCOV_FLAVOR DRCOV_VERSION"),
    ("crates/gndli-cli/src/lib.rs", "run_with_argv0_io"),
    ("crates/gndli-cli/src/sandbox_os/launcher.rs", "run_in_launcher_captured"),
    ("crates/gndli-cli/src/sandbox_os/mod.rs", "run_in_bwrap_captured"),
    (
        "crates/gndli-cli/src/workbench_ws.rs",
        "KEY_VALUE_PRESS KEY_VALUE_RELEASE encode_gdin encode_gdkb encode_gdpt",
    ),
    ("crates/gndli-core/src/fast_map.rs", "FastEntry"),
    ("crates/gndli-core/src/modes.rs", "AlignLog2"),
    ("crates/gndli-core/src/pattern.rs", "MAX_PATTERN_SET_PATTERNS PatternSet"),
    ("crates/gndli-core/src/wal.rs", "MemoryWal"),
    ("crates/gndli-decomp/src/calls.rs", "infer_proto_from_lifted"),
    ("crates/gndli-decomp/src/slice.rs", "slice_function slice_lifted_function"),
    ("crates/gndli-emu/src/alloc_wire/mod.rs", "DEFAULT_STACK_REDZONE"),
    ("crates/gndli-emu/src/mem/translate.rs", "MTE_GRANULE_SIZE"),
    ("crates/gndli-emu/src/sanitizer.rs", "MsanLite"),
    ("crates/gndli-emu/src/sanitizer_filter.rs", "SpanEntry SpanIndex"),
    ("crates/gndli-emu/src/ttd.rs", "DEFAULT_CHECKPOINT_INTERVAL"),
    ("crates/gndli-ffi/src/api.rs", "live_session_count"),
    ("crates/gndli-ffi/src/marshal.rs", "tracked_string_count"),
    ("crates/gndli-ir/src/egraph.rs", "simplify_expr_egraph"),
    ("crates/gndli-ir/src/lib.rs", "build_mid_func_with_info"),
    ("crates/gndli-ir/src/lower.rs", "lower_function"),
    ("crates/gndli-ir/src/opt_analysis.rs", "compute_known_bits"),
    ("crates/gndli-ir/src/simba.rs", "simplify_expr_simba"),
    (
        "crates/gndli-ir/src/stack/mod.rs",
        "block_stack_offsets promote_stack_slots promote_stack_slots_with_view",
    ),
    ("crates/gndli-jit/src/wasm_jit/superblock.rs", "compile_superblock_to_wasm"),
    ("crates/gndli-jit/src/wasm_jit/tlb.rs", "WASM_TLB_BYTES WASM_TLB_ENTRY_SIZE"),
    ("crates/gndli-lift/src/cfg.rs", "compute_function_sig"),
    ("crates/gndli-loader/src/base_find.rs", "parse_ihex parse_srec"),
    ("crates/gndli-loader/src/bsim_auto.rs", "diff_programs_with_mode"),
    (
        "crates/gndli-loader/src/bsim_lifted.rs",
        "compute_cfg_edge_hash compute_topological_md_index",
    ),
    ("crates/gndli-loader/src/bsim_spp.rs", "spp_hash"),
    (
        "crates/gndli-loader/src/fw_containers/asn1_im4p.rs",
        "Im4pMetadata decompress_complzss parse_im4p_metadata",
    ),
    ("crates/gndli-loader/src/fw_containers/fwsg_mbn.rs", "FwsgSegmentSpec encode_fwsg_v1"),
    (
        "crates/gndli-loader/src/fw_containers/hex_srec_uf2.rs",
        "UF2_FLAG_EXTENSION_TAGS UF2_FLAG_MD5_PRESENT",
    ),
    ("crates/gndli-loader/src/migrate.rs", "apply_migration"),
    (
        "crates/gndli-loader/src/object_meta.rs",
        "ELF_SYMVER_KEY_PREFIX extract_elf_build_id extract_elf_gnu_debuglink "
        "extract_elf_symbol_versions",
    ),
    ("crates/gndli-loader/src/patch.rs", "patch_export patch_export_with_options"),
    ("crates/gndli-loader/src/patch_ext.rs", "repack_macho_fat"),
    ("crates/gndli-loader/src/patch_fmt.rs", "convert_pt_note_to_pt_load resign_macho_adhoc"),
    ("crates/gndli-loader/src/patch_va.rs", "resign_macho_adhoc_slice"),
    (
        "crates/gndli-loader/src/polyglot/android.rs",
        "ApkV4IdSig DalvikOpcodeMeta dalvik_opcode_meta parse_apk_v4_idsig",
    ),
    (
        "crates/gndli-loader/src/raw.rs",
        "load_file_with_recipe load_firmware_container load_firmware_container_into",
    ),
    ("crates/gndli-loader/src/seeders_ext.rs", "resolve_itanium_rtti"),
    ("crates/gndli-loader/src/text_diff.rs", "FunctionTextDiff"),
    ("crates/gndli-loader/src/transform.rs", "apply_transform_chain"),
    (
        "crates/gndli-loader/src/unwind_hints.rs",
        "parse_arm_exidx parse_macho_function_starts parse_pe_pdata_arm64 parse_pe_pdata_x64",
    ),
    (
        "crates/gndli-lua/src/bridge.rs",
        "core_introspection_to_lua core_reset_options_from_lua introspect_chip_to_lua "
        "reset_chip_from_lua",
    ),
    ("crates/gndli-lua/src/transform.rs", "DEFAULT_MAX_TRANSFORM_OUTPUT_BYTES"),
    (
        "crates/gndli-query/src/deobf.rs",
        "cluster_mid_stubs hash_api_name_with resolve_api_hash_with stub_blocks_from_mid",
    ),
    ("crates/gndli-query/src/facts.rs", "TaintSpec extract_facts"),
    ("crates/gndli-query/src/promote.rs", "evaluate_probe"),
    (
        "crates/gndli-query/src/sarif.rs",
        "SarifOptions findings_to_sarif findings_to_sarif_json "
        "findings_to_sarif_json_with_options findings_to_sarif_with_options",
    ),
    ("crates/gndli-query/src/smt_z3_fmt.rs", "EncodedSmt encode_smtlib2"),
    ("crates/gndli-query/src/source_mount_tier.rs", "AnalysisScope"),
    (
        "crates/gndli-query/src/store_io.rs",
        "compute_binary_digest compute_binary_digest_with_spec",
    ),
    ("crates/gndli-query/src/symbex_live.rs", "concolic_from_snapshot_func"),
    ("crates/gndli-query/src/symbex_mem.rs", "promote_finding_with_emu"),
    ("crates/gndli-query/src/taint_concolic.rs", "detect_lut_loads"),
    (
        "crates/gndli-query/src/verify_recomp.rs",
        "GONDELI_ELF_NOTE_NAME decode_gondeli_elf_note fail_closed_if_unverified",
    ),
    ("crates/gndli-sandbox-launch/src/seccomp/mod.rs", "host_syscall_table"),
    ("crates/gndli-sandbox-launch/src/windows_policy.rs", "FILE_EXECUTE_RIGHT"),
    (
        "crates/gndli-sleigh/src/hash.rs",
        "CtorSemanticDiff diff_ctor_semantic_hashes hash_spec_model_constructors",
    ),
    (
        "crates/gndli-specs/src/lib.rs",
        "ExtractReport GHIDRA_RELEASE extract_to_dir get_spec_entry get_spec_file",
    ),
    ("crates/gndli-sys/src/boards.rs", "attach_dart_iommu attach_riscv_iommu attach_vtd_iommu"),
    ("crates/gndli-sys/src/boot_arm.rs", "build_arm_virt_dtb"),
    ("crates/gndli-sys/src/boot_fdt.rs", "build_aarch64_virt_dtb build_riscv64_virt_dtb"),
    ("crates/gndli-sys/src/bus.rs", "StubPeripheral UnmodeledPeripheral"),
    (
        "crates/gndli-sys/src/firewall_ip.rs",
        "FIREWALL_PERIPH_MMIO_SIZE RegionFirewallPeriph RegisterFirewallPeriph",
    ),
    ("crates/gndli-sys/src/gdb.rs", "GdbStubMemoryConn InMemoryConnection"),
    ("crates/gndli-sys/src/gdb_xml.rs", "gdb_register_list synthesize_target_xml"),
    (
        "crates/gndli-sys/src/kmemleak.rs",
        "KernelSymbol KernelSymsFormat detect_kernel_syms_format lookup_kernel_symbol "
        "parse_system_map",
    ),
    (
        "crates/gndli-sys/src/machine_cluster.rs",
        "PeerBusBridge PeerBusBridgeState SharedRamPhys",
    ),
    (
        "crates/gndli-sys/src/mmu/armv8m_sau.rs",
        "Armv8mMpu IdauRegion MPU_CTRL_ENABLE MPU_CTRL_PRIVDEFENA MpuRegion TableIdau",
    ),
    ("crates/gndli-sys/src/mmu/mod.rs", "SparsePhysMem"),
    ("crates/gndli-sys/src/periph/cortex_m/decoder.rs", "CortexMSysDecoder"),
    ("crates/gndli-sys/src/periph/cortex_m/mod.rs", "SharedPeripheral"),
    (
        "crates/gndli-sys/src/periph/pci.rs",
        "PCI_CMD_IO_SPACE PCI_CMD_MEM_SPACE PCI_ECAM_DEFAULT_SIZE",
    ),
    ("crates/gndli-sys/src/periph/serial_buses.rs", "I2cRegDevice SpiMemDevice SpmiRegDevice"),
    (
        "crates/gndli-sys/src/periph/soc.rs",
        "CLK_REG_DIV_BASE CLK_REG_ENABLE_HI CLK_REG_ENABLE_LO ClockGate MAX_NVRAM_BYTES "
        "MAX_SOC_DOMAINS Nvram RST_REG_ASSERT_HI RST_REG_ASSERT_LO RST_REG_CAUSE "
        "RST_REG_COUNT RST_REG_PULSE_HI RST_REG_PULSE_LO ResetController",
    ),
    (
        "crates/gndli-sys/src/periph/virtio.rs",
        "VIRTIO_IRQ_CONFIG_CHANGE VIRTIO_STATUS_ACKNOWLEDGE VIRTIO_STATUS_DRIVER "
        "VIRTIO_STATUS_DRIVER_OK VIRTIO_STATUS_FAILED VIRTIO_STATUS_FEATURES_OK",
    ),
    ("crates/gndli-sys/src/periph/virtio_gpu.rs", "VIRTIO_GPU_RESP_ERR_INVALID_CONTEXT_ID"),
    ("crates/gndli-sys/src/periph/virtio_input.rs", "VIRTIO_INPUT_CFG_UNSET"),
    (
        "crates/gndli-sys/src/plugin.rs",
        "GNDLI_PLUGIN_ERR_BUFFER_TOO_SMALL GNDLI_PLUGIN_ERR_GENERIC ffi_guard",
    ),
    ("crates/gndli-sys/src/smp.rs", "SBI_EXT_HSM"),
    (
        "crates/gndli-sys/src/soc.rs",
        "CoreFuzzConfig CoreFuzzDriver CoreFuzzRunResult PeerStepPolicy",
    ),
    (
        "crates/gndli-sys/src/sys_sanitizers.rs",
        "CrossChipTsan DEFAULT_MAX_SANITIZER_REPORTS DataRaceReport KasanBugKind KasanConfig "
        "KasanShadowCheck KasanViolation KmsanHook KmsanViolation SharedCrossChipTsan "
        "SharedKmsan TsanAccess",
    ),
    (
        "crates/gndli-sys/src/world/spec.rs",
        "DmaLinkSpec GpioLinkSpec IrqLinkSpec NullModemSpec RouterSpec WorldSharedRamSpec",
    ),
)

GATE_P_PLUS_BASELINE: frozenset[tuple[str, str]] = frozenset(
    (path, name) for path, names in GATE_P_PLUS_BASELINE_BY_FILE for name in names.split()
)
