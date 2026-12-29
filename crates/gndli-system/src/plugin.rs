//! Strict `#[repr(C)]` out-of-tree plugin ABI (`GndliPluginV1`) and `catch_unwind` wrapper.
//!
//! This is the **only** module in `gndli-system` permitted to contain `unsafe` code. Every
//! `unsafe` operation carries a `// SAFETY:` justification, every callback uses the C-ABI
//! compatible `extern "C-unwind"` convention and is invoked inside `std::panic::catch_unwind`
//! so an in-process panicking Rust `extern "C-unwind"` plugin cannot abort the host process.
//! Independently compiled Rust `cdylib` plugins (which link a separate `libstd` unwinding
//! runtime) **must** still wrap callback bodies in [`ffi_guard`] to prevent `SIGABRT` on
//! foreign exceptions. Any plugin omitting `snapshot_*` callbacks loudly sets
//! [`Peripheral::ttd_supported`] to `false`.

use core::any::Any;
use core::ffi::c_void;
use core::slice;
use std::panic::{AssertUnwindSafe, UnwindSafe, catch_unwind};
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
use std::path::{Component, Path, PathBuf};
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
use std::sync::Arc;
use std::sync::Mutex;

use gndli_sleigh::ExecutionFidelity;

use crate::bus::{BusError, Peripheral};
use crate::error::SysError;
use crate::time::SimTime;
use crate::trust::BusTxn;

/// Required 8-byte magic header in [`GndliPluginV1::magic`].
pub const GNDLI_PLUGIN_MAGIC: [u8; 8] = *b"GNDLIPLG";

/// Current plugin ABI version (`1`).
pub const GNDLI_PLUGIN_ABI_V1: u32 = 1;

/// Plugin callback status: success.
pub const GNDLI_PLUGIN_OK: i32 = 0;
/// Plugin callback status: generic device error.
pub const GNDLI_PLUGIN_ERR_GENERIC: i32 = -1;
/// Plugin callback status: invalid register offset.
pub const GNDLI_PLUGIN_ERR_BAD_OFFSET: i32 = -2;
/// Plugin callback status: invalid access width.
pub const GNDLI_PLUGIN_ERR_BAD_SIZE: i32 = -3;
/// Plugin callback status: callback panicked (caught via [`ffi_guard`] or `catch_unwind`).
pub const GNDLI_PLUGIN_ERR_PANIC: i32 = -4;
/// Plugin callback status: operation unsupported (e.g. snapshot omitted).
pub const GNDLI_PLUGIN_ERR_UNSUPPORTED: i32 = -5;
/// Plugin callback status: caller buffer too small.
pub const GNDLI_PLUGIN_ERR_BUFFER_TOO_SMALL: i32 = -6;
/// Plugin callback status: corrupt snapshot payload.
pub const GNDLI_PLUGIN_ERR_CORRUPT: i32 = -7;

/// Upper bound on plugin snapshot size (`64 MiB`) preventing OOM from malformed plugins.
pub const MAX_PLUGIN_SNAPSHOT_BYTES: usize = 64 * 1024 * 1024;

/// Maximum accepted plugin name length in bytes.
pub const MAX_PLUGIN_NAME_BYTES: usize = 256;

/// Exported symbol name queried by `load_dynamic_plugin`.
pub const GNDLI_PLUGIN_SYMBOL: &[u8] = b"gndli_plugin_v1\0";

/// Constructor callback signature (`cfg` may be null when `cfg_len == 0`).
pub type PluginCreateFn =
    unsafe extern "C-unwind" fn(cfg: *const u8, cfg_len: usize, out_ctx: *mut *mut c_void) -> i32;

/// Destructor callback signature.
pub type PluginDestroyFn = unsafe extern "C-unwind" fn(ctx: *mut c_void);

/// MMIO read callback signature.
pub type PluginMmioReadFn =
    unsafe extern "C-unwind" fn(ctx: *mut c_void, offset: u64, buf: *mut u8, len: usize) -> i32;

/// MMIO write callback signature.
pub type PluginMmioWriteFn =
    unsafe extern "C-unwind" fn(ctx: *mut c_void, offset: u64, data: *const u8, len: usize) -> i32;

/// Virtual-time tick callback signature (`SimTime` split into low/high 64-bit words).
pub type PluginTickFn =
    unsafe extern "C-unwind" fn(ctx: *mut c_void, now_ps_lo: u64, now_ps_hi: u64) -> i32;

/// Interrupt-acknowledge callback signature.
pub type PluginIrqAckFn = unsafe extern "C-unwind" fn(ctx: *mut c_void, irq: u32) -> i32;

/// Snapshot byte-length query callback signature.
pub type PluginSnapshotLenFn =
    unsafe extern "C-unwind" fn(ctx: *mut c_void, out_len: *mut usize) -> i32;

/// Snapshot serialization callback signature.
pub type PluginSnapshotWriteFn = unsafe extern "C-unwind" fn(
    ctx: *mut c_void,
    buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32;

/// Snapshot deserialization callback signature.
pub type PluginSnapshotRestoreFn =
    unsafe extern "C-unwind" fn(ctx: *mut c_void, data: *const u8, len: usize) -> i32;

/// Strict `#[repr(C)]` vtable exported by external `cdylib` or C peripheral plugins.
///
/// Zero Rust-ABI types cross this boundary. All function pointers use `extern "C-unwind"`,
/// which matches the standard C calling convention while permitting [`PluginPeripheral`]
/// to intercept in-process Rust panics safely via `std::panic::catch_unwind` (separately
/// compiled Rust `cdylib`s must still wrap callback bodies in [`ffi_guard`]).
///
/// # Thread-Safety & Ownership Contract
/// - The opaque `ctx` written by `create` must be safe to transfer across threads (`Send`).
/// - If `create` returns a non-zero status or unwinds after writing a non-null `*out_ctx`,
///   [`PluginPeripheral::from_vtable`] invokes `destroy(ctx)` once; plugins must therefore leave
///   `*out_ctx` either null or valid for `destroy` on every failure path.
/// - `snapshot_len` and `snapshot_write` may be called from any thread while no mutable callback
///   (`mmio_read`, `mmio_write`, `tick`, `irq_ack`, `snapshot_restore`, `destroy`) is running.
///   [`PluginPeripheral::snapshot`] serializes concurrent `snapshot_len`/`snapshot_write` calls
///   with an internal mutex, so those callbacks need only perform read-only or serialized-safe
///   access to `ctx`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GndliPluginV1 {
    /// Must equal [`GNDLI_PLUGIN_MAGIC`].
    pub magic: [u8; 8],
    /// Must equal [`GNDLI_PLUGIN_ABI_V1`].
    pub abi_version: u32,
    /// Honest [`ExecutionFidelity`] tag (`0=Architectural, 1=Behavioral, 2=Stubbed, 3=Unmodeled`).
    pub fidelity: u8,
    /// Reserved padding bytes (must be `0`).
    pub reserved: [u8; 3],
    /// Pointer to UTF-8 plugin name (non-null, valid for `name_len` bytes).
    pub name: *const u8,
    /// Byte length of plugin name (`1..=MAX_PLUGIN_NAME_BYTES`).
    pub name_len: usize,
    /// MMIO aperture size in bytes (must be `> 0`).
    pub mmio_size: u64,
    /// Required instance constructor.
    pub create: Option<PluginCreateFn>,
    /// Required instance destructor.
    pub destroy: Option<PluginDestroyFn>,
    /// Required MMIO read handler.
    pub mmio_read: Option<PluginMmioReadFn>,
    /// Required MMIO write handler.
    pub mmio_write: Option<PluginMmioWriteFn>,
    /// Optional virtual-time tick handler.
    pub tick: Option<PluginTickFn>,
    /// Optional IRQ acknowledgement handler.
    pub irq_ack: Option<PluginIrqAckFn>,
    /// Optional snapshot length query (all three `snapshot_*` must be `Some` for TTD).
    pub snapshot_len: Option<PluginSnapshotLenFn>,
    /// Optional snapshot writer.
    pub snapshot_write: Option<PluginSnapshotWriteFn>,
    /// Optional snapshot restorer.
    pub snapshot_restore: Option<PluginSnapshotRestoreFn>,
}

/// Convenience wrapper for Rust plugin authors: executes `f` inside `catch_unwind`,
/// converting any panic into [`GNDLI_PLUGIN_ERR_PANIC`].
#[must_use]
pub fn ffi_guard<F: FnOnce() -> i32 + UnwindSafe>(f: F) -> i32 {
    catch_unwind(f).unwrap_or(GNDLI_PLUGIN_ERR_PANIC)
}

/// Safe [`Peripheral`] adapter owning an instantiated [`GndliPluginV1`] context.
pub struct PluginPeripheral {
    name: String,
    fidelity: ExecutionFidelity,
    vtable: GndliPluginV1,
    ctx: *mut c_void,
    snapshot_lock: Mutex<()>,
    ttd_supported: bool,
    #[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
    _library: Option<Arc<libloading::Library>>,
}

impl core::fmt::Debug for PluginPeripheral {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PluginPeripheral")
            .field("name", &self.name)
            .field("fidelity", &self.fidelity)
            .field("mmio_size", &self.vtable.mmio_size)
            .field("ttd_supported", &self.ttd_supported)
            .finish_non_exhaustive()
    }
}

// SAFETY: `PluginPeripheral` owns `ctx` exclusively, `vtable` holds immutable function pointers,
// and `from_vtable` requires `ctx` to be safe to transfer across threads (`Send`).
unsafe impl Send for PluginPeripheral {}

// SAFETY: `PluginPeripheral` only accesses `ctx` through `&self` inside `snapshot(&self)`, which
// acquires `self.snapshot_lock` so `snapshot_len`/`snapshot_write` never run concurrently with
// one another, while Rust's aliasing rules ensure no `&mut self` callback runs concurrently.
// `from_vtable` requires `snapshot_len`/`snapshot_write` to be read-only / serialized-safe when
// invoked from any thread.
unsafe impl Sync for PluginPeripheral {}

impl PluginPeripheral {
    /// Validate `vtable` and instantiate a [`PluginPeripheral`] with configuration bytes `cfg`.
    ///
    /// # Safety
    /// - All non-null callbacks in `vtable` must honor [`GndliPluginV1`] and outlive `Self`.
    /// - If `vtable.name` is non-null, it must be readable for `vtable.name_len` bytes here.
    /// - `ctx` from `create` must be safe to send across threads (`Send`); if `create` fails or
    ///   unwinds after writing a non-null `*out_ctx`, it must be valid for one `destroy` call.
    /// - `snapshot_len`/`snapshot_write` (if set) must perform only read-only or serialized-safe
    ///   access from any thread while no `&mut self` callback runs.
    pub unsafe fn from_vtable(vtable: GndliPluginV1, cfg: &[u8]) -> Result<Self, SysError> {
        let ValidatedVtable {
            name,
            fidelity,
            ttd_supported,
        } =
            // SAFETY: caller guarantees `vtable.name` is readable for `name_len` when non-null.
            unsafe { validate_vtable(&vtable)? };
        let create = vtable
            .create
            .ok_or_else(|| SysError::Plugin("plugin missing `create` callback".to_string()))?;
        let mut ctx: *mut c_void = core::ptr::null_mut();
        let cfg_ptr = if cfg.is_empty() {
            core::ptr::null()
        } else {
            cfg.as_ptr()
        };
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `create` is a validated `GndliPluginV1` constructor; `cfg_ptr` is either
            // null (when `cfg.is_empty()`) or valid for `cfg.len()` bytes; `out_ctx` points
            // to stack-owned initialized `ctx`.
            unsafe { create(cfg_ptr, cfg.len(), &mut ctx) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        if status != GNDLI_PLUGIN_OK {
            if !ctx.is_null()
                && let Some(destroy) = vtable.destroy
            {
                let _caught = catch_unwind(AssertUnwindSafe(|| {
                    // SAFETY: `create` failed or panicked after writing a non-null `ctx`; the
                    // `from_vtable` contract requires it to be valid for one `destroy` call.
                    unsafe { destroy(ctx) }
                }));
            }
            if status == GNDLI_PLUGIN_ERR_PANIC {
                return Err(SysError::Plugin(format!(
                    "plugin `{name}` panicked inside `create`"
                )));
            }
            return Err(SysError::Plugin(format!(
                "plugin `{name}` `create` failed with status {status}"
            )));
        }
        Ok(Self {
            name,
            fidelity,
            vtable,
            ctx,
            snapshot_lock: Mutex::new(()),
            ttd_supported,
            #[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
            _library: None,
        })
    }

    /// Invoke the optional `irq_ack` callback for `irq`.
    pub fn irq_ack(&mut self, irq: u32) -> Result<(), BusError> {
        let Some(cb) = self.vtable.irq_ack else {
            return Ok(());
        };
        let ctx = self.ctx;
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `cb` is a validated `GndliPluginV1` callback; `ctx` is owned by `self`
            // and exclusively accessed via `&mut self`.
            unsafe { cb(ctx, irq) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, 0, status)
    }
}

impl Drop for PluginPeripheral {
    fn drop(&mut self) {
        if let Some(destroy) = self.vtable.destroy {
            let ctx = self.ctx;
            let _caught = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: `destroy` is called at most once in `Drop` with the `ctx` pointer
                // produced by `create`; `_library` is declared after `ctx` so the DSO remains
                // mapped until after `destroy` finishes.
                unsafe { destroy(ctx) }
            }));
        }
        self.ctx = core::ptr::null_mut();
    }
}

impl Peripheral for PluginPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        self.fidelity
    }

    fn size(&self) -> u64 {
        self.vtable.mmio_size
    }

    fn read(&mut self, offset: u64, txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        if buf.is_empty() {
            return Ok(());
        }
        let cb = self.vtable.mmio_read.ok_or_else(|| BusError::DeviceFault {
            component: self.name.clone(),
            msg: "missing `mmio_read` callback".to_string(),
        })?;
        let ctx = self.ctx;
        let ptr = buf.as_mut_ptr();
        let len = buf.len();
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `cb` is validated; `ctx` is exclusively borrowed via `&mut self`;
            // `len > 0` so `ptr` is non-null and valid for `len` writable bytes for this call.
            unsafe { cb(ctx, offset, ptr, len) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, txn.addr, status)
    }

    fn write(&mut self, offset: u64, txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        if data.is_empty() {
            return Ok(());
        }
        let cb = self
            .vtable
            .mmio_write
            .ok_or_else(|| BusError::DeviceFault {
                component: self.name.clone(),
                msg: "missing `mmio_write` callback".to_string(),
            })?;
        let ctx = self.ctx;
        let ptr = data.as_ptr();
        let len = data.len();
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `cb` is validated; `ctx` is exclusively borrowed via `&mut self`;
            // `len > 0` so `ptr` is non-null and valid for `len` readable bytes for this call.
            unsafe { cb(ctx, offset, ptr, len) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, txn.addr, status)
    }

    fn tick(&mut self, now: SimTime) -> Result<(), BusError> {
        let Some(cb) = self.vtable.tick else {
            return Ok(());
        };
        let ctx = self.ctx;
        let lo = now.as_ps() as u64;
        let hi = (now.as_ps() >> 64) as u64;
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `cb` is validated; `ctx` is exclusively borrowed via `&mut self`.
            unsafe { cb(ctx, lo, hi) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, 0, status)
    }

    fn reset(&mut self) -> Result<(), BusError> {
        Ok(())
    }

    fn ttd_supported(&self) -> bool {
        self.ttd_supported
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        if !self.ttd_supported {
            return Err(BusError::SnapshotUnsupported {
                component: self.name.clone(),
            });
        }
        let len_cb = self
            .vtable
            .snapshot_len
            .ok_or_else(|| BusError::SnapshotUnsupported {
                component: self.name.clone(),
            })?;
        let write_cb = self
            .vtable
            .snapshot_write
            .ok_or_else(|| BusError::SnapshotUnsupported {
                component: self.name.clone(),
            })?;
        let _guard = self
            .snapshot_lock
            .lock()
            .map_err(|_poisoned| BusError::DeviceFault {
                component: self.name.clone(),
                msg: "plugin snapshot lock poisoned".to_string(),
            })?;
        let ctx = self.ctx;
        let mut needed: usize = 0;
        let st_len = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `len_cb` is validated; `ctx` is live; `&mut needed` is a valid stack `usize`.
            unsafe { len_cb(ctx, &mut needed) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, 0, st_len)?;
        if needed > MAX_PLUGIN_SNAPSHOT_BYTES {
            return Err(BusError::DeviceFault {
                component: self.name.clone(),
                msg: format!(
                    "plugin snapshot length {needed} exceeds cap {MAX_PLUGIN_SNAPSHOT_BYTES}"
                ),
            });
        }
        let mut buf = vec![0u8; needed];
        let mut written: usize = 0;
        let ptr = if buf.is_empty() {
            core::ptr::null_mut()
        } else {
            buf.as_mut_ptr()
        };
        let st_wr = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `write_cb` is validated; `ptr` is valid for `needed` writable bytes
            // (or null when `needed == 0`); `&mut written` is valid stack storage.
            unsafe { write_cb(ctx, ptr, needed, &mut written) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, 0, st_wr)?;
        if written > needed {
            return Err(BusError::SnapshotCorrupt {
                component: self.name.clone(),
                msg: format!("plugin reported written={written} > cap={needed}"),
            });
        }
        buf.truncate(written);
        Ok(buf)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if !self.ttd_supported {
            return Err(BusError::SnapshotUnsupported {
                component: self.name.clone(),
            });
        }
        let cb = self
            .vtable
            .snapshot_restore
            .ok_or_else(|| BusError::SnapshotUnsupported {
                component: self.name.clone(),
            })?;
        let ctx = self.ctx;
        let ptr = if data.is_empty() {
            core::ptr::null()
        } else {
            data.as_ptr()
        };
        let len = data.len();
        let status = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: `cb` is validated; `ctx` is exclusively borrowed via `&mut self`;
            // `ptr` is valid for `len` readable bytes (or null when `len == 0`).
            unsafe { cb(ctx, ptr, len) }
        }))
        .unwrap_or(GNDLI_PLUGIN_ERR_PANIC);
        map_status(&self.name, 0, status)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ValidatedVtable {
    name: String,
    fidelity: ExecutionFidelity,
    ttd_supported: bool,
}

/// # Safety
/// Caller guarantees that if `v.name` is non-null, it is valid to read `v.name_len` bytes.
unsafe fn validate_vtable(v: &GndliPluginV1) -> Result<ValidatedVtable, SysError> {
    if v.magic != GNDLI_PLUGIN_MAGIC {
        return Err(SysError::Plugin(format!(
            "invalid plugin magic {:?}",
            v.magic
        )));
    }
    if v.abi_version != GNDLI_PLUGIN_ABI_V1 {
        return Err(SysError::Plugin(format!(
            "unsupported plugin ABI version {} (expected {})",
            v.abi_version, GNDLI_PLUGIN_ABI_V1
        )));
    }
    if v.reserved != [0, 0, 0] {
        return Err(SysError::Plugin(
            "plugin reserved header bytes must be zero".to_string(),
        ));
    }
    let fidelity = match v.fidelity {
        0 => ExecutionFidelity::Architectural,
        1 => ExecutionFidelity::Behavioral,
        2 => ExecutionFidelity::Stubbed,
        3 => ExecutionFidelity::Unmodeled,
        other => {
            return Err(SysError::Plugin(format!(
                "invalid plugin fidelity discriminant {other}"
            )));
        }
    };
    if v.name.is_null() || v.name_len == 0 || v.name_len > MAX_PLUGIN_NAME_BYTES {
        return Err(SysError::Plugin(
            "plugin name pointer must be non-null with length in 1..=256".to_string(),
        ));
    }
    // SAFETY: validated non-null and bounded `name_len`; caller guarantees readable lifetime.
    let name_bytes = unsafe { slice::from_raw_parts(v.name, v.name_len) };
    let name = core::str::from_utf8(name_bytes)
        .map_err(|e| SysError::Plugin(format!("plugin name is not valid UTF-8: {e}")))?
        .to_string();
    if v.mmio_size == 0 {
        return Err(SysError::Plugin(format!(
            "plugin `{name}` mmio_size must be non-zero"
        )));
    }
    if v.create.is_none() || v.destroy.is_none() {
        return Err(SysError::Plugin(format!(
            "plugin `{name}` must provide both `create` and `destroy` callbacks"
        )));
    }
    if v.mmio_read.is_none() || v.mmio_write.is_none() {
        return Err(SysError::Plugin(format!(
            "plugin `{name}` must provide both `mmio_read` and `mmio_write` callbacks"
        )));
    }
    let ttd_supported =
        v.snapshot_len.is_some() && v.snapshot_write.is_some() && v.snapshot_restore.is_some();
    Ok(ValidatedVtable {
        name,
        fidelity,
        ttd_supported,
    })
}

fn map_status(component: &str, addr: u64, status: i32) -> Result<(), BusError> {
    match status {
        GNDLI_PLUGIN_OK => Ok(()),
        GNDLI_PLUGIN_ERR_PANIC => Err(BusError::PluginPanic {
            component: component.to_string(),
        }),
        GNDLI_PLUGIN_ERR_BAD_OFFSET => Err(BusError::Unmapped { addr }),
        GNDLI_PLUGIN_ERR_BAD_SIZE => Err(BusError::InvalidSize { size: 0 }),
        GNDLI_PLUGIN_ERR_UNSUPPORTED => Err(BusError::SnapshotUnsupported {
            component: component.to_string(),
        }),
        GNDLI_PLUGIN_ERR_CORRUPT => Err(BusError::SnapshotCorrupt {
            component: component.to_string(),
            msg: "plugin reported corrupt snapshot".to_string(),
        }),
        other => Err(BusError::DeviceFault {
            component: component.to_string(),
            msg: format!("plugin returned error status {other}"),
        }),
    }
}

/// Dynamically load a `cdylib` peripheral plugin exporting `gndli_plugin_v1`.
///
/// # Safety
/// Loading a dynamic shared object executes its platform constructors and trusts the DSO
/// to export a valid `extern "C-unwind" fn() -> *const GndliPluginV1` symbol named
/// `gndli_plugin_v1`.
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
pub unsafe fn load_dynamic_plugin(path: &Path, cfg: &[u8]) -> Result<PluginPeripheral, SysError> {
    // SAFETY: caller accepts executing shared-library initializers for `path`.
    let lib = unsafe {
        libloading::Library::new(path)
            .map_err(|e| SysError::Plugin(format!("failed to load `{}`: {e}", path.display())))?
    };
    let vtable_ptr = {
        // SAFETY: caller guarantees symbol `gndli_plugin_v1` matches the `GndliPluginV1` getter ABI.
        let sym: libloading::Symbol<'_, unsafe extern "C-unwind" fn() -> *const GndliPluginV1> = unsafe {
            lib.get(GNDLI_PLUGIN_SYMBOL).map_err(|e| {
                SysError::Plugin(format!(
                    "missing symbol `gndli_plugin_v1` in `{}`: {e}",
                    path.display()
                ))
            })?
        };
        catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: symbol resolved and matches the getter signature; `lib` stays loaded.
            unsafe { sym() }
        }))
        .map_err(|_panic| {
            SysError::Plugin("plugin `gndli_plugin_v1` getter panicked".to_string())
        })?
    };
    if vtable_ptr.is_null() {
        return Err(SysError::Plugin(
            "plugin `gndli_plugin_v1` returned null vtable pointer".to_string(),
        ));
    }
    if !vtable_ptr.is_aligned() {
        return Err(SysError::Plugin(
            "plugin `gndli_plugin_v1` returned misaligned vtable pointer".to_string(),
        ));
    }
    // SAFETY: verified non-null and properly aligned; `lib` stays alive and `GndliPluginV1` is
    // `Copy`.
    let vtable = unsafe { *vtable_ptr };
    // SAFETY: `vtable` points to symbols inside `lib`, which is moved into `PluginPeripheral`
    // and kept alive until after `destroy` runs in `Drop`.
    let mut periph = unsafe { PluginPeripheral::from_vtable(vtable, cfg)? };
    periph._library = Some(Arc::new(lib));
    Ok(periph)
}

#[cfg(all(feature = "dynamic-plugins", unix, not(target_family = "wasm")))]
const fn unix_o_nofollow() -> i32 {
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ))]
    {
        0x8000
    }
    #[cfg(all(
        target_os = "linux",
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        ))
    ))]
    {
        0x2_0000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
    ))]
    {
        0x0100
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
    )))]
    {
        0
    }
}

/// Safe opt-in wrapper around [`load_dynamic_plugin`] for an explicitly user-trusted DSO path.
///
/// Validates via `std::fs::symlink_metadata` (without following symlinks) that no normal parent
/// directory component is a symlink and that `path` refers to a regular, non-symlink file; on
/// Unix, also opens the file with `O_NOFOLLOW` and checks `File::metadata` before loading (bare
/// filenames without a directory separator are prefixed with `./` so `dlopen` opens the same file
/// instead of searching `LD_LIBRARY_PATH`; note the residual POSIX TOCTOU window before `dlopen`
/// resolves the path string remains). Native DSO loading executes arbitrary shared-object
/// initializers and trusts the library to honor the [`GndliPluginV1`] ABI; callers (such as CLI
/// entrypoints) must require an explicit user-supplied plugin path and refuse invocation under
/// `--secure` or untrusted execution modes.
///
/// All `unsafe` FFI and `libloading` calls remain confined to this module so higher-layer crates
/// can retain crate-level `#![forbid(unsafe_code)]`.
#[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
pub fn load_trusted_dynamic_plugin(path: &Path, cfg: &[u8]) -> Result<PluginPeripheral, SysError> {
    let owned_dot;
    let resolved = if path.parent().is_none_or(|p| p.as_os_str().is_empty()) {
        owned_dot = Path::new(".").join(path);
        owned_dot.as_path()
    } else {
        path
    };
    if let Some(parent) = resolved.parent() {
        let mut prefix = PathBuf::new();
        for comp in parent.components() {
            prefix.push(comp);
            if matches!(comp, Component::Normal(_)) {
                let pmeta = std::fs::symlink_metadata(&prefix).map_err(|e| {
                    SysError::Plugin(format!(
                        "failed to stat plugin parent directory `{}`: {e}",
                        prefix.display()
                    ))
                })?;
                if pmeta.file_type().is_symlink() {
                    return Err(SysError::Plugin(format!(
                        "plugin `{}` traverses symlink parent directory `{}`",
                        resolved.display(),
                        prefix.display()
                    )));
                }
            }
        }
    }
    let meta = std::fs::symlink_metadata(resolved).map_err(|e| {
        SysError::Plugin(format!(
            "failed to stat plugin `{}`: {e}",
            resolved.display()
        ))
    })?;
    let ft = meta.file_type();
    if ft.is_symlink() || !ft.is_file() {
        return Err(SysError::Plugin(format!(
            "plugin `{}` must be a regular non-symlink file",
            resolved.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(unix_o_nofollow())
            .open(resolved)
            .map_err(|e| {
                SysError::Plugin(format!(
                    "failed to open plugin `{}` without following symlinks: {e}",
                    resolved.display()
                ))
            })?;
        let fd_meta = file.metadata().map_err(|e| {
            SysError::Plugin(format!(
                "failed to inspect plugin `{}`: {e}",
                resolved.display()
            ))
        })?;
        if !fd_meta.file_type().is_file() {
            return Err(SysError::Plugin(format!(
                "plugin `{}` must be a regular non-symlink file",
                resolved.display()
            )));
        }
    }
    // SAFETY: user-trusted native DSO opt-in boundary (callers enforce explicit CLI/config opt-in
    // and disallow `--secure`). Ancestor symlink checks, `symlink_metadata`, and (on Unix)
    // `O_NOFOLLOW` + `File::metadata` above verified `resolved` is a regular non-symlink file
    // (with bare filenames pinned to `./`); `load_dynamic_plugin` resolves `gndli_plugin_v1`,
    // guards its getter with `catch_unwind`, checks non-null and alignment, validates
    // magic/ABI/vtable, and keeps the `Library` alive inside `PluginPeripheral`.
    unsafe { load_dynamic_plugin(resolved, cfg) }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::time::ChipId;
    use crate::trust::{AccessKind, SecurityState};

    /// # Safety
    /// Test callback invoked by `PluginPeripheral::from_vtable`.
    unsafe extern "C-unwind" fn ok_create(_: *const u8, _: usize, out: *mut *mut c_void) -> i32 {
        ffi_guard(|| {
            // SAFETY: `out` is valid stack storage supplied by `PluginPeripheral::from_vtable`.
            unsafe { *out = Box::into_raw(Box::new(0u32)).cast::<c_void>() };
            GNDLI_PLUGIN_OK
        })
    }

    /// # Safety
    /// Test destructor invoked once by `PluginPeripheral::drop`.
    unsafe extern "C-unwind" fn ok_destroy(ctx: *mut c_void) {
        if !ctx.is_null() {
            // SAFETY: `ctx` was allocated via `Box::into_raw` in `ok_create`.
            let _boxed = unsafe { Box::from_raw(ctx.cast::<u32>()) };
        }
    }

    /// # Safety
    /// Test read callback; `ctx` is a live `u32` and `buf` is valid for `len` bytes.
    unsafe extern "C-unwind" fn ok_read(ctx: *mut c_void, _: u64, buf: *mut u8, len: usize) -> i32 {
        // SAFETY: `ctx` points to a valid `u32` owned by `PluginPeripheral`.
        let v = unsafe { *ctx.cast::<u32>() }.to_le_bytes();
        // SAFETY: `buf` is valid for `len` writable bytes.
        let dst = unsafe { slice::from_raw_parts_mut(buf, len) };
        for (i, b) in dst.iter_mut().enumerate() {
            *b = v.get(i).copied().unwrap_or(0);
        }
        GNDLI_PLUGIN_OK
    }

    /// # Safety
    /// Test write callback that intentionally panics to verify `catch_unwind` isolation.
    unsafe extern "C-unwind" fn panic_write(_: *mut c_void, _: u64, _: *const u8, _: usize) -> i32 {
        panic!("intentional plugin panic");
    }

    #[test]
    fn plugin_abi_validation_panic_safety_and_null_snapshot() {
        let name = b"demo-plugin";
        let base = GndliPluginV1 {
            magic: GNDLI_PLUGIN_MAGIC,
            abi_version: GNDLI_PLUGIN_ABI_V1,
            fidelity: 1,
            reserved: [0; 3],
            name: name.as_ptr(),
            name_len: name.len(),
            mmio_size: 0x100,
            create: Some(ok_create),
            destroy: Some(ok_destroy),
            mmio_read: Some(ok_read),
            mmio_write: Some(panic_write),
            tick: None,
            irq_ack: None,
            snapshot_len: None,
            snapshot_write: None,
            snapshot_restore: None,
        };

        let mut bad = base;
        bad.magic = *b"BADMAGIC";
        // SAFETY: `bad.name` points to stack-lived `name`.
        assert!(unsafe { PluginPeripheral::from_vtable(bad, &[]) }.is_err());

        let mut bad_v = base;
        bad_v.abi_version = 99;
        // SAFETY: `bad_v.name` points to stack-lived `name`.
        assert!(unsafe { PluginPeripheral::from_vtable(bad_v, &[]) }.is_err());

        let mut bad_c = base;
        bad_c.create = None;
        // SAFETY: `bad_c.name` points to stack-lived `name`.
        assert!(unsafe { PluginPeripheral::from_vtable(bad_c, &[]) }.is_err());

        // SAFETY: all callbacks and `name` adhere to `GndliPluginV1`.
        let mut p = unsafe { PluginPeripheral::from_vtable(base, &[]) }.unwrap();
        assert!(!p.ttd_supported());
        assert!(matches!(
            p.snapshot(),
            Err(BusError::SnapshotUnsupported { .. })
        ));
        let txn = BusTxn::cpu(
            ChipId(0),
            0,
            4,
            AccessKind::Write,
            SecurityState::NonSecure,
            1,
        );
        assert!(matches!(
            p.write(0, &txn, &[1, 2, 3, 4]),
            Err(BusError::PluginPanic { .. })
        ));
        let mut out = [0u8; 4];
        p.read(0, &txn, &mut out).unwrap();
        assert_eq!(out, [0; 4]);
    }

    #[cfg(all(feature = "dynamic-plugins", not(target_family = "wasm")))]
    #[test]
    fn trusted_dynamic_plugin_rejects_missing_dir_and_symlink() {
        let base = std::env::temp_dir().join(format!("gndli_plug_test_{}", std::process::id()));
        let _rm = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        let missing = base.join("does_not_exist.so");
        assert!(load_trusted_dynamic_plugin(&missing, &[]).is_err());

        let err = load_trusted_dynamic_plugin(&base, &[]).err().unwrap();
        assert!(err.to_string().contains("regular non-symlink file"));

        let dummy = base.join("not_a_dso.so");
        std::fs::write(&dummy, b"not an elf").unwrap();

        #[cfg(unix)]
        {
            let link = base.join("link.so");
            std::os::unix::fs::symlink(&dummy, &link).unwrap();
            let err = load_trusted_dynamic_plugin(&link, &[]).err().unwrap();
            assert!(err.to_string().contains("regular non-symlink file"));
        }

        // Regular non-ELF file passes the symlink/regular-file check and fails in `libloading`.
        let err = load_trusted_dynamic_plugin(&dummy, &[]).err().unwrap();
        assert!(err.to_string().contains("failed to load"));

        let _rm = std::fs::remove_dir_all(&base);
    }

    static FAIL_DESTROYED: AtomicUsize = AtomicUsize::new(0);

    /// # Safety
    /// Test constructor writing a non-null `ctx` before returning an error status.
    unsafe extern "C-unwind" fn fail_create_with_ctx(
        _: *const u8,
        _: usize,
        out: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: `out` is valid stack storage supplied by `PluginPeripheral::from_vtable`.
        unsafe { *out = Box::into_raw(Box::new(42u32)).cast::<c_void>() };
        GNDLI_PLUGIN_ERR_GENERIC
    }

    /// # Safety
    /// Test constructor writing a non-null `ctx` before panicking.
    unsafe extern "C-unwind" fn panic_create_with_ctx(
        _: *const u8,
        _: usize,
        out: *mut *mut c_void,
    ) -> i32 {
        // SAFETY: `out` is valid stack storage supplied by `PluginPeripheral::from_vtable`.
        unsafe { *out = Box::into_raw(Box::new(99u32)).cast::<c_void>() };
        panic!("panic after writing out_ctx");
    }

    /// # Safety
    /// Test destructor reclaiming a `Box<u32>` and incrementing `FAIL_DESTROYED`.
    unsafe extern "C-unwind" fn counting_destroy(ctx: *mut c_void) {
        if !ctx.is_null() {
            let _prev = FAIL_DESTROYED.fetch_add(1, Ordering::SeqCst);
            // SAFETY: `ctx` was allocated via `Box::into_raw(Box::<u32>)`.
            let _boxed = unsafe { Box::from_raw(ctx.cast::<u32>()) };
        }
    }

    /// # Safety
    /// Test read callback that panics if invoked (used to verify zero-length skip).
    unsafe extern "C-unwind" fn panic_read(_: *mut c_void, _: u64, _: *mut u8, _: usize) -> i32 {
        panic!("read must not be invoked for zero-length buffer");
    }

    #[test]
    fn from_vtable_frees_ctx_on_create_error_and_panic() {
        let name = b"fail-create";
        let before = FAIL_DESTROYED.load(Ordering::SeqCst);
        let mut vt = GndliPluginV1 {
            magic: GNDLI_PLUGIN_MAGIC,
            abi_version: GNDLI_PLUGIN_ABI_V1,
            fidelity: 1,
            reserved: [0; 3],
            name: name.as_ptr(),
            name_len: name.len(),
            mmio_size: 0x100,
            create: Some(fail_create_with_ctx),
            destroy: Some(counting_destroy),
            mmio_read: Some(ok_read),
            mmio_write: Some(panic_write),
            tick: None,
            irq_ack: None,
            snapshot_len: None,
            snapshot_write: None,
            snapshot_restore: None,
        };
        // SAFETY: `vt` satisfies `GndliPluginV1` and writes a valid `Box<u32>` on failure.
        assert!(unsafe { PluginPeripheral::from_vtable(vt, &[]) }.is_err());
        assert_eq!(FAIL_DESTROYED.load(Ordering::SeqCst), before + 1);

        vt.create = Some(panic_create_with_ctx);
        // SAFETY: `vt` satisfies `GndliPluginV1` and writes a valid `Box<u32>` before unwinding.
        assert!(unsafe { PluginPeripheral::from_vtable(vt, &[]) }.is_err());
        assert_eq!(FAIL_DESTROYED.load(Ordering::SeqCst), before + 2);
    }

    #[test]
    fn zero_len_read_and_write_return_ok_without_invoking_callback() {
        let name = b"zero-len";
        let vt = GndliPluginV1 {
            magic: GNDLI_PLUGIN_MAGIC,
            abi_version: GNDLI_PLUGIN_ABI_V1,
            fidelity: 1,
            reserved: [0; 3],
            name: name.as_ptr(),
            name_len: name.len(),
            mmio_size: 0x100,
            create: Some(ok_create),
            destroy: Some(ok_destroy),
            mmio_read: Some(panic_read),
            mmio_write: Some(panic_write),
            tick: None,
            irq_ack: None,
            snapshot_len: None,
            snapshot_write: None,
            snapshot_restore: None,
        };
        // SAFETY: all callbacks and `name` adhere to `GndliPluginV1`.
        let mut p = unsafe { PluginPeripheral::from_vtable(vt, &[]) }.unwrap();
        let txn = BusTxn::cpu(
            ChipId(0),
            0,
            0,
            AccessKind::Read,
            SecurityState::NonSecure,
            1,
        );
        p.read(0, &txn, &mut []).unwrap();
        p.write(0, &txn, &[]).unwrap();
    }

    #[cfg(all(feature = "dynamic-plugins", unix, not(target_family = "wasm")))]
    #[test]
    fn trusted_dynamic_plugin_rejects_symlink_parent() {
        let base =
            std::env::temp_dir().join(format!("gndli_plug_parent_test_{}", std::process::id()));
        let _rm = std::fs::remove_dir_all(&base);
        let real_dir = base.join("real");
        std::fs::create_dir_all(&real_dir).unwrap();
        let dummy = real_dir.join("not_a_dso.so");
        std::fs::write(&dummy, b"not an elf").unwrap();
        let link_dir = base.join("link_dir");
        std::os::unix::fs::symlink(&real_dir, &link_dir).unwrap();

        let via_link = link_dir.join("not_a_dso.so");
        let err = load_trusted_dynamic_plugin(&via_link, &[]).err().unwrap();
        assert!(
            err.to_string().contains("symlink parent directory"),
            "unexpected error: {err}"
        );

        let _rm = std::fs::remove_dir_all(&base);
    }
}
