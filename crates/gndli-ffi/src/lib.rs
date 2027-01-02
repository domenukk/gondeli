//! Layer 5 thin C ABI bindings for embedding Gondeli.
//!
//! All sessions are exposed across the C ABI strictly via opaque, ABA-immune
//! generational handles (`GndliHandle = u64`) managed by [`ptr_guard::HandleTable`].
//! Raw Rust pointers are never returned as session handles.

pub mod api;
pub mod asm_api;
pub mod disasm_api;
mod dto;
mod emu;
pub mod emu_api;
mod emu_api_ext;
mod emu_hooks;
mod emu_support;
mod emu_user;
pub mod error;
mod marshal;
pub mod pattern_api;
pub mod ptr_guard;
mod sandbox;
mod session;
mod sys;
pub mod sys_api;
mod world;
pub mod world_api;

pub use api::{
    GndliFuncCallback, gndli_abi_version, gndli_apply_migration_json, gndli_assemble,
    gndli_cwe_scan_json, gndli_decompile_json, gndli_diff_bsim_json, gndli_disasm_json,
    gndli_emu_run_json, gndli_for_each_function, gndli_format_ir_json,
    gndli_get_global_sandbox_mode, gndli_last_error, gndli_list_functions_json, gndli_load_bytes,
    gndli_load_isa_gisa, gndli_mcp_dispatch_json, gndli_project_info_json, gndli_run_gndql_json,
    gndli_session_free, gndli_session_new, gndli_session_set_cache_dir,
    gndli_session_set_no_decompile, gndli_session_set_sandbox_mode, gndli_session_set_sleigh_dir,
    gndli_set_global_sandbox_mode, gndli_set_symbol, gndli_string_free, gndli_version,
    live_session_count,
};
pub use asm_api::{gndli_asm_assemble, gndli_asm_free, gndli_asm_new, gndli_asm_new_gisa};
pub use disasm_api::{
    gndli_disasm_bytes_json, gndli_disasm_free, gndli_disasm_new, gndli_disasm_new_gisa,
    gndli_disasm_set_mode,
};
pub use emu_api::{
    GndliCodeCallback, GndliMemCallback, GndliSyscallCallback, GndliUserOpCallback,
    gndli_check_no_rwx, gndli_emu_begin_dirty_log, gndli_emu_bp_add, gndli_emu_bp_remove,
    gndli_emu_free, gndli_emu_get_mem_taint, gndli_emu_get_pc, gndli_emu_get_reg_taint,
    gndli_emu_icount, gndli_emu_jit_stats_json, gndli_emu_linux_stdio_json, gndli_emu_load_elf,
    gndli_emu_mem_map, gndli_emu_mem_protect, gndli_emu_mem_read, gndli_emu_mem_unmap,
    gndli_emu_mem_write, gndli_emu_new, gndli_emu_new_gisa, gndli_emu_reg_read,
    gndli_emu_reg_write, gndli_emu_restore, gndli_emu_restore_dirty, gndli_emu_run,
    gndli_emu_set_code_hook, gndli_emu_set_jit, gndli_emu_set_mem_hook, gndli_emu_set_pc,
    gndli_emu_set_safe_mode_json, gndli_emu_set_sanitizers_json, gndli_emu_set_syscall_hook,
    gndli_emu_set_taint_mode, gndli_emu_set_userop_hook, gndli_emu_snapshot,
    gndli_emu_snapshot_free, gndli_emu_state_digest, gndli_emu_step, gndli_emu_stop_dirty_log,
    gndli_emu_taint_mem, gndli_emu_taint_reg,
};
pub use error::{FfiError, GndliStatus};
pub use marshal::tracked_string_count;
pub use pattern_api::{gndli_pattern_scan_bytes_json, gndli_pattern_scan_json};
pub use ptr_guard::{
    DecodedHandle, GEN_SHIFT, GndliHandle, HandleError, HandleKind, HandleTable, INVALID_HANDLE,
    KIND_SHIFT, MAX_GEN, StringRegistry, decode_handle, pack_handle,
};
pub use sys_api::{
    GndliMmioCallback, gndli_machine_add_chip, gndli_machine_boot_linux,
    gndli_machine_chip_add_mmio, gndli_machine_chip_get_pc, gndli_machine_chip_ids_json,
    gndli_machine_chip_info_json, gndli_machine_chip_introspect_json, gndli_machine_chip_map_ram,
    gndli_machine_chip_raise_irq, gndli_machine_chip_read_ram, gndli_machine_chip_reg_read,
    gndli_machine_chip_reg_write, gndli_machine_chip_reset, gndli_machine_chip_reset_ex,
    gndli_machine_chip_scan_kmemleak_json, gndli_machine_chip_set_halted,
    gndli_machine_chip_set_jit, gndli_machine_chip_set_pc, gndli_machine_chip_step,
    gndli_machine_chip_write_ram, gndli_machine_free, gndli_machine_new, gndli_machine_new_board,
    gndli_machine_reset, gndli_machine_restore, gndli_machine_run_quanta, gndli_machine_snapshot,
    gndli_machine_snapshot_free, gndli_machine_state_digest, gndli_machine_ttd_free,
    gndli_machine_ttd_info_json, gndli_machine_ttd_record, gndli_machine_ttd_seek,
    gndli_machine_ttd_start,
};
pub use world_api::{
    gndli_world_free, gndli_world_from_spec_json, gndli_world_is_stopped, gndli_world_new,
    gndli_world_pause_chip, gndli_world_pause_cluster, gndli_world_pause_machine,
    gndli_world_reset, gndli_world_restore, gndli_world_restore_chip, gndli_world_restore_cluster,
    gndli_world_restore_machine, gndli_world_resume_chip, gndli_world_resume_cluster,
    gndli_world_resume_machine, gndli_world_reverse_quantum_json, gndli_world_run_quanta,
    gndli_world_serial_drain, gndli_world_serial_write, gndli_world_set_link_profile_json,
    gndli_world_snapshot, gndli_world_snapshot_chip, gndli_world_snapshot_cluster,
    gndli_world_snapshot_free, gndli_world_snapshot_from_bytes, gndli_world_snapshot_machine,
    gndli_world_snapshot_to_bytes, gndli_world_start, gndli_world_status_json,
    gndli_world_step_chip, gndli_world_step_machine, gndli_world_step_world, gndli_world_stop,
    gndli_world_sub_snapshot_free,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 5;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-ffi";

/// Direct internal workspace dependencies of `gndli-ffi`.
pub const DIRECT_DEPS: &[&str] = &[gndli_core::CRATE_NAME, gndli_agent::CRATE_NAME];

/// Stable C ABI version number exported by `gndli-ffi`.
pub const ABI_VERSION: u32 = 1;

/// Maximum single-transfer FFI buffer size in bytes (`256 MiB`).
pub const MAX_FFI_BYTES: usize = 256 * 1024 * 1024;

/// Maximum byte span accepted by a single FFI memory map, unmap, or protect call (`256 MiB`).
pub const MAX_FFI_MEM_MAP_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum cumulative 4 KiB mapped pages permitted per emulator or chip via FFI (`1 GiB`).
pub const MAX_FFI_TOTAL_MAPPED_PAGES: usize = 262_144;

/// Maximum byte span accepted by a single FFI memory taint get/set call (`16 MiB`).
pub const MAX_FFI_TAINT_BYTES: usize = 16 * 1024 * 1024;

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_ffi() {
        assert_eq!(CRATE_NAME, "gndli-ffi");
        assert_eq!(LAYER, 5);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 2);
        assert!(!gndli_core::CRATE_NAME.is_empty());
        assert!(!gndli_agent::CRATE_NAME.is_empty());
        assert_eq!(gndli_abi_version(), ABI_VERSION);
    }
}
