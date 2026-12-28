//! Strongly-typed JSON RPC request and response DTOs for full-system (`sys_*`) endpoints.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::rpc_types::AddrInput;

/// Request parameters for `sys_upload_kernel`, `sys_upload_initrd`, `sys_upload_dtb`, and
/// `sys_restore`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysBinaryPayloadParams {
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) hex: Option<String>,
}

/// Response returned by `sys_upload_kernel`, `sys_upload_initrd`, and `sys_upload_dtb`.
#[derive(Debug, Serialize)]
pub(crate) struct SysUploadResponse {
    pub(crate) staged: &'static str,
    pub(crate) bytes: usize,
}

/// Request parameters for `sys_boot`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysBootParams {
    #[serde(default)]
    pub(crate) board: Option<String>,
    #[serde(default)]
    pub(crate) ram_mb: Option<u64>,
    #[serde(default)]
    pub(crate) width: Option<u64>,
    #[serde(default)]
    pub(crate) height: Option<u64>,
    #[serde(default)]
    pub(crate) enable_gpu: Option<bool>,
    #[serde(default)]
    pub(crate) enable_input: Option<bool>,
    #[serde(default)]
    pub(crate) enable_simplefb: Option<bool>,
    #[serde(default)]
    pub(crate) simplefb_format: Option<String>,
    #[serde(default)]
    pub(crate) simplefb_base: Option<AddrInput>,
    #[serde(default)]
    pub(crate) is_raw_bin: Option<bool>,
    #[serde(default)]
    pub(crate) load_addr: Option<AddrInput>,
    #[serde(default)]
    pub(crate) entry: Option<AddrInput>,
    #[serde(default)]
    pub(crate) boot_el2: Option<bool>,
    #[serde(default)]
    pub(crate) fast_priv: Option<bool>,
    #[serde(default)]
    pub(crate) cmdline: Option<String>,
    #[serde(default)]
    pub(crate) kernel_hex: Option<String>,
    #[serde(default)]
    pub(crate) bytes_hex: Option<String>,
    #[serde(default)]
    pub(crate) initrd_hex: Option<String>,
}

/// Response returned by `sys_boot`.
#[derive(Debug, Serialize)]
pub(crate) struct SysBootResponse {
    pub(crate) board: &'static str,
    pub(crate) ram_mb: u64,
    pub(crate) entry: String,
    pub(crate) entry_offset: u64,
    pub(crate) kernel_bytes: usize,
    pub(crate) initrd_bytes: usize,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) gpu_base: Option<String>,
    pub(crate) kbd_base: Option<String>,
    pub(crate) ptr_base: Option<String>,
    pub(crate) simplefb_base: Option<String>,
    pub(crate) is_raw_bin: bool,
    pub(crate) fast_priv: bool,
}

/// Request parameters for `sys_run`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysRunParams {
    #[serde(default)]
    pub(crate) quanta: Option<u64>,
    #[serde(default)]
    pub(crate) max_insns: Option<u64>,
}

/// Response returned by `sys_run`.
#[derive(Debug, Serialize)]
pub(crate) struct SysRunResponse {
    pub(crate) exit: String,
    pub(crate) insns: u64,
    pub(crate) total_insns: u64,
    pub(crate) halted: bool,
    pub(crate) waiting_for_irq: bool,
    pub(crate) serial_tx_hex: String,
    pub(crate) frame_seq: u64,
    pub(crate) frame_ready: bool,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

/// Request parameters for `sys_serial_write`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysSerialWriteParams {
    #[serde(default)]
    pub(crate) hex: Option<String>,
    #[serde(default)]
    pub(crate) text: Option<String>,
}

/// Response returned by `sys_serial_write`.
#[derive(Debug, Serialize)]
pub(crate) struct SysSerialWriteResponse {
    pub(crate) written: usize,
}

/// Request parameters for `sys_input_key`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysInputKeyParams {
    #[serde(default)]
    pub(crate) code: Option<u64>,
    #[serde(default)]
    pub(crate) value: Option<i64>,
    #[serde(default)]
    pub(crate) pressed: Option<bool>,
}

/// Pointer event kind accepting either string labels (`rel`/`abs`/`button`/`wheel`) or codes `0..=3`.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum PointerKindInput {
    Code(u64),
    Name(String),
}

/// Request parameters for `sys_input_pointer`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysInputPointerParams {
    #[serde(default)]
    pub(crate) kind: Option<PointerKindInput>,
    #[serde(default)]
    pub(crate) x: Option<i64>,
    #[serde(default)]
    pub(crate) y: Option<i64>,
    #[serde(default)]
    pub(crate) dx: Option<i64>,
    #[serde(default)]
    pub(crate) dy: Option<i64>,
    #[serde(default)]
    pub(crate) wheel: Option<i64>,
    #[serde(default)]
    pub(crate) button: Option<u64>,
    #[serde(default)]
    pub(crate) pressed: Option<bool>,
}

/// Response returned by `sys_input_key` and `sys_input_pointer`.
#[derive(Debug, Serialize)]
pub(crate) struct SysInputDeliveredResponse {
    pub(crate) delivered: usize,
}

/// Response returned by `sys_regs`.
#[derive(Debug, Serialize)]
pub(crate) struct SysRegsResponse {
    pub(crate) board: Option<&'static str>,
    pub(crate) exit: String,
    pub(crate) pc: String,
    pub(crate) pc_offset: u64,
    pub(crate) icount: u64,
    pub(crate) total_insns: u64,
    pub(crate) halted: bool,
    pub(crate) waiting_for_irq: bool,
    pub(crate) priv_level: u8,
    pub(crate) regs: BTreeMap<String, String>,
}

/// Request parameters for `sys_snapshot`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysSnapshotParams {
    #[serde(default)]
    pub(crate) hex: Option<bool>,
}

/// Response returned by `sys_snapshot`.
#[derive(Debug, Serialize)]
pub(crate) struct SysSnapshotResponse {
    pub(crate) bytes: usize,
    pub(crate) blob_ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) bytes_hex: Option<String>,
}

/// Response returned by `sys_restore`.
#[derive(Debug, Serialize)]
pub(crate) struct SysRestoreResponse {
    pub(crate) restored: bool,
    pub(crate) bytes: usize,
}

/// Response returned by `sys_reset`.
#[derive(Debug, Serialize)]
pub(crate) struct SysResetResponse {
    pub(crate) reset: bool,
}

/// Request parameters for `sys_stop`.
#[derive(Debug, Default, Deserialize)]
pub(crate) struct SysStopParams {
    #[serde(default)]
    pub(crate) clear_staged: Option<bool>,
}

/// Response returned by `sys_stop`.
#[derive(Debug, Serialize)]
pub(crate) struct SysStopResponse {
    pub(crate) stopped: bool,
    pub(crate) cleared_staged: bool,
}
