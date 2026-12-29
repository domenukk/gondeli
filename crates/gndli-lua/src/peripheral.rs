// SPDX-License-Identifier: MIT OR Apache-2.0
//! Custom MMIO peripheral ([`LuaPeripheral`]) implementing `gndli_system::Peripheral` in Lua 5.4.

use core::any::Any;
use core::fmt;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use cit_lua::{LuaBytes, LuaMultiValue, LuaValue};
use gndli_sleigh::ExecutionFidelity;
use gndli_system::{BusError, BusTxn, Peripheral};

use crate::runtime::{
    LuaConfig, LuaEngine, LuaError, MAX_STRING_BYTES_CAP, lua_int_to_u64, u64_to_lua_int,
};

/// Default IRQ line raised when Lua calls `raise_irq()` with no argument.
pub const DEFAULT_PERIPHERAL_IRQ: u32 = 0;

/// Four-byte envelope header guarding serialized [`LuaPeripheral`] snapshot payloads.
pub const PERIPHERAL_SNAPSHOT_MAGIC: &[u8; 4] = b"GLP1";

/// Maximum number of simultaneously asserted pending IRQ lines (also enforced in snapshots).
pub const MAX_PENDING_IRQS: usize = 4_096;

const PERIPH_HOST_MOD: &str = "periph";

type IrqCallback = Arc<dyn Fn(u32) + Send + Sync>;

struct IrqState {
    default_irq: u32,
    pending: BTreeSet<u32>,
    pending_notifications: Vec<u32>,
    callback: Option<IrqCallback>,
}

/// Custom SoC MMIO peripheral backed by a dedicated sandboxed Lua 5.4 [`LuaEngine`].
///
/// The Lua script must define:
/// - `function on_read(offset, size) -> integer | bytes`
/// - `function on_write(offset, size, val)`
///
/// Optional callbacks:
/// - `function on_reset()`
/// - `function on_snapshot() -> string` (JSON or raw bytes)
/// - `function on_restore(state_bytes)`
///
/// Host helpers exposed to the script (both global and under `periph.*` for IRQ control):
/// - `raise_irq([irq])` / `periph.raise_irq([irq])`
/// - `clear_irq([irq])` / `periph.clear_irq([irq])`
/// - `periph.name()`, `periph.base()`, `periph.size()`
pub struct LuaPeripheral {
    name: String,
    base: u64,
    size: u64,
    fidelity: ExecutionFidelity,
    engine: Arc<LuaEngine>,
    irq_state: Arc<Mutex<IrqState>>,
    has_reset: bool,
    has_snapshot: bool,
    has_restore: bool,
}

impl fmt::Debug for LuaPeripheral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaPeripheral")
            .field("name", &self.name)
            .field("base", &self.base)
            .field("size", &self.size)
            .field("fidelity", &self.fidelity)
            .field("has_reset", &self.has_reset)
            .field("has_snapshot", &self.has_snapshot)
            .field("has_restore", &self.has_restore)
            .finish()
    }
}

impl LuaPeripheral {
    /// Compile and initialize a [`LuaPeripheral`] from Lua 5.4 source text.
    pub fn from_source(
        name: impl Into<String>,
        base: u64,
        size: u64,
        source: &str,
        config: LuaConfig,
    ) -> Result<Self, LuaError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(LuaError::InvalidConfig(
                "peripheral name must not be empty".to_string(),
            ));
        }
        if size == 0 {
            return Err(LuaError::InvalidConfig(
                "peripheral size must be > 0".to_string(),
            ));
        }
        if base.checked_add(size).is_none() {
            return Err(LuaError::InvalidConfig(format!(
                "peripheral range {base:#x} + {size:#x} overflows u64"
            )));
        }
        let engine = Arc::new(LuaEngine::new(config)?);
        let irq_state = Arc::new(Mutex::new(IrqState {
            default_irq: DEFAULT_PERIPHERAL_IRQ,
            pending: BTreeSet::new(),
            pending_notifications: Vec::new(),
            callback: None,
        }));
        register_periph_helpers(&engine, &name, base, size, &irq_state)?;
        engine.exec(source)?;
        if !engine.has_function("on_read")? {
            return Err(LuaError::NotFound(format!(
                "peripheral `{name}` script must define `on_read(offset, size)`"
            )));
        }
        if !engine.has_function("on_write")? {
            return Err(LuaError::NotFound(format!(
                "peripheral `{name}` script must define `on_write(offset, size, val)`"
            )));
        }
        let has_reset = engine.has_function("on_reset")?;
        let has_snapshot = engine.has_function("on_snapshot")?;
        let has_restore = engine.has_function("on_restore")?;
        Ok(Self {
            name,
            base,
            size,
            fidelity: ExecutionFidelity::Behavioral,
            engine,
            irq_state,
            has_reset,
            has_snapshot,
            has_restore,
        })
    }

    /// Return the physical base address configured for this peripheral.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }

    /// Override the [`ExecutionFidelity`] reported to `BusRouter`.
    #[must_use]
    pub const fn with_fidelity(mut self, fidelity: ExecutionFidelity) -> Self {
        self.fidelity = fidelity;
        self
    }

    /// Set the default IRQ line used when Lua invokes `raise_irq()` with no argument.
    pub fn with_default_irq(self, irq: u32) -> Result<Self, LuaError> {
        let mut guard = self
            .irq_state
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        guard.default_irq = irq;
        drop(guard);
        Ok(self)
    }

    /// Register a host callback notified whenever the Lua script raises an IRQ.
    pub fn with_irq_callback<F>(self, callback: F) -> Result<Self, LuaError>
    where
        F: Fn(u32) + Send + Sync + 'static,
    {
        let mut guard = self
            .irq_state
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        guard.callback = Some(Arc::new(callback));
        drop(guard);
        Ok(self)
    }

    /// Clear all currently asserted IRQ lines from the host side.
    pub fn clear_irqs(&self) -> Result<(), LuaError> {
        let mut guard = self
            .irq_state
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        guard.pending.clear();
        Ok(())
    }

    /// Borrow the dedicated [`LuaEngine`] powering this peripheral.
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    fn device_fault(&self, err: impl fmt::Display) -> BusError {
        BusError::DeviceFault {
            component: self.name.clone(),
            msg: err.to_string(),
        }
    }

    /// Deliver IRQ notifications queued during a Lua call after `LuaEngine`'s VM lock is dropped.
    fn flush_irq_callbacks(&self) {
        let drained = {
            let mut guard = match self.irq_state.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            if guard.pending_notifications.is_empty() {
                return;
            }
            DrainedIrqCallbacks {
                irqs: core::mem::take(&mut guard.pending_notifications),
                callback: guard.callback.clone(),
            }
        };
        if let Some(callback) = drained.callback {
            for irq in drained.irqs {
                callback(irq);
            }
        }
    }

    fn check_bounds(&self, offset: u64, len: usize) -> Result<(), BusError> {
        if len == 0 {
            return Err(BusError::InvalidSize { size: 0 });
        }
        let end = offset.checked_add(len as u64).ok_or(BusError::Overflow {
            addr: self.base.wrapping_add(offset),
            size: len as u64,
        })?;
        if end > self.size {
            return Err(BusError::Unmapped {
                addr: self.base.saturating_add(offset),
            });
        }
        Ok(())
    }
}

impl Peripheral for LuaPeripheral {
    fn name(&self) -> &str {
        &self.name
    }

    fn fidelity(&self) -> ExecutionFidelity {
        self.fidelity
    }

    fn size(&self) -> u64 {
        self.size
    }

    fn read(&mut self, offset: u64, _txn: &BusTxn, buf: &mut [u8]) -> Result<(), BusError> {
        self.check_bounds(offset, buf.len())?;
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(offset)),
            LuaValue::Int(u64_to_lua_int(buf.len() as u64)),
        ]);
        let call_res = self.engine.call("on_read", args);
        self.flush_irq_callbacks();
        let ret = call_res.map_err(|err| self.device_fault(err))?;
        match ret {
            LuaValue::Int(val) => {
                if buf.len() > 8 {
                    return Err(BusError::InvalidSize {
                        size: buf.len() as u64,
                    });
                }
                let raw = lua_int_to_u64(val).to_le_bytes();
                buf.copy_from_slice(&raw[..buf.len()]);
                Ok(())
            }
            LuaValue::Bytes(bytes) if bytes.len() == buf.len() => {
                buf.copy_from_slice(&bytes);
                Ok(())
            }
            other => Err(self.device_fault(format!(
                "on_read must return an integer or {}-byte string, got {}",
                buf.len(),
                other.type_name()
            ))),
        }
    }

    fn write(&mut self, offset: u64, _txn: &BusTxn, data: &[u8]) -> Result<(), BusError> {
        self.check_bounds(offset, data.len())?;
        if data.len() > 8 {
            return Err(BusError::InvalidSize {
                size: data.len() as u64,
            });
        }
        let mut raw = [0u8; 8];
        raw[..data.len()].copy_from_slice(data);
        let val = u64::from_le_bytes(raw);
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(offset)),
            LuaValue::Int(u64_to_lua_int(data.len() as u64)),
            LuaValue::Int(u64_to_lua_int(val)),
        ]);
        let call_res = self.engine.call("on_write", args);
        self.flush_irq_callbacks();
        let _ignored = call_res.map_err(|err| self.device_fault(err))?;
        Ok(())
    }

    fn pending_irq(&self) -> Option<u32> {
        let guard = match self.irq_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.pending.iter().next().copied()
    }

    fn pending_irqs(&self) -> Vec<u32> {
        let guard = match self.irq_state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.pending.iter().copied().collect()
    }

    fn reset(&mut self) -> Result<(), BusError> {
        self.clear_irqs().map_err(|err| self.device_fault(err))?;
        if self.has_reset {
            let call_res = self.engine.call("on_reset", LuaMultiValue::new());
            self.flush_irq_callbacks();
            let _ignored = call_res.map_err(|err| self.device_fault(err))?;
        }
        Ok(())
    }

    fn ttd_supported(&self) -> bool {
        self.has_snapshot && self.has_restore
    }

    fn snapshot(&self) -> Result<Vec<u8>, BusError> {
        if !self.has_snapshot || !self.has_restore {
            return Err(BusError::SnapshotUnsupported {
                component: self.name.clone(),
            });
        }
        let call_res = self.engine.call("on_snapshot", LuaMultiValue::new());
        self.flush_irq_callbacks();
        let ret = call_res.map_err(|err| self.device_fault(err))?;
        let payload = match ret {
            LuaValue::Bytes(bytes) => bytes,
            other => {
                return Err(self.device_fault(format!(
                    "on_snapshot must return a string/bytes, got {}",
                    other.type_name()
                )));
            }
        };
        let irqs = self.pending_irqs();
        encode_snapshot(&self.name, &irqs, &payload)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), BusError> {
        if !self.has_snapshot || !self.has_restore {
            return Err(BusError::SnapshotUnsupported {
                component: self.name.clone(),
            });
        }
        let max_payload = self
            .engine
            .config()
            .max_memory_bytes
            .min(MAX_STRING_BYTES_CAP);
        let decoded = decode_snapshot(&self.name, data, max_payload)?;
        let new_pending: BTreeSet<u32> = decoded.pending_irqs.into_iter().collect();
        let prev_pending = {
            let mut guard = self
                .irq_state
                .lock()
                .map_err(|err| self.device_fault(err))?;
            guard.pending_notifications.clear();
            core::mem::replace(&mut guard.pending, new_pending)
        };
        let call_res = self
            .engine
            .call("on_restore", LuaBytes::from(decoded.payload));
        match call_res {
            Ok(_) => {
                self.flush_irq_callbacks();
                Ok(())
            }
            Err(err) => {
                let mut guard = match self.irq_state.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                guard.pending = prev_pending;
                guard.pending_notifications.clear();
                drop(guard);
                Err(BusError::SnapshotCorrupt {
                    component: self.name.clone(),
                    msg: err.to_string(),
                })
            }
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct DecodedPeripheralSnapshot {
    pending_irqs: Vec<u32>,
    payload: Vec<u8>,
}

fn encode_snapshot(name: &str, irqs: &[u32], payload: &[u8]) -> Result<Vec<u8>, BusError> {
    if irqs.len() > MAX_PENDING_IRQS {
        return Err(BusError::DeviceFault {
            component: name.to_string(),
            msg: format!("pending IRQ count {} exceeds snapshot limit", irqs.len()),
        });
    }
    let payload_len = u32::try_from(payload.len()).map_err(|err| BusError::DeviceFault {
        component: name.to_string(),
        msg: format!("snapshot payload too large: {err}"),
    })?;
    let total = 4 + 4 + (irqs.len() * 4) + 4 + payload.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(PERIPHERAL_SNAPSHOT_MAGIC);
    out.extend_from_slice(&(irqs.len() as u32).to_le_bytes());
    for &irq in irqs {
        out.extend_from_slice(&irq.to_le_bytes());
    }
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(payload);
    Ok(out)
}

fn decode_snapshot(
    name: &str,
    data: &[u8],
    max_payload: usize,
) -> Result<DecodedPeripheralSnapshot, BusError> {
    let corrupt = |msg: &str| BusError::SnapshotCorrupt {
        component: name.to_string(),
        msg: msg.to_string(),
    };
    if data.len() < 12 || &data[..4] != PERIPHERAL_SNAPSHOT_MAGIC {
        return Err(corrupt("invalid or truncated peripheral snapshot header"));
    }
    let irq_count = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if irq_count > MAX_PENDING_IRQS {
        return Err(corrupt("IRQ count exceeds snapshot limit"));
    }
    let irqs_end = 8usize
        .checked_add(irq_count.saturating_mul(4))
        .ok_or_else(|| corrupt("IRQ section overflow"))?;
    let payload_len_end = irqs_end
        .checked_add(4)
        .ok_or_else(|| corrupt("payload length header overflow"))?;
    if data.len() < payload_len_end {
        return Err(corrupt("truncated IRQ list in peripheral snapshot"));
    }
    let mut pending_irqs = Vec::with_capacity(irq_count);
    let mut prev_irq: Option<u32> = None;
    for &chunk in data[8..irqs_end].as_chunks::<4>().0 {
        let irq = u32::from_le_bytes(chunk);
        if let Some(prev) = prev_irq
            && irq <= prev
        {
            return Err(corrupt("pending IRQs are unsorted or duplicated"));
        }
        prev_irq = Some(irq);
        pending_irqs.push(irq);
    }
    let payload_len = u32::from_le_bytes([
        data[irqs_end],
        data[irqs_end + 1],
        data[irqs_end + 2],
        data[irqs_end + 3],
    ]) as usize;
    if payload_len > max_payload {
        return Err(corrupt("snapshot payload exceeds engine memory limit"));
    }
    let expected_end = payload_len_end
        .checked_add(payload_len)
        .ok_or_else(|| corrupt("payload length overflow"))?;
    if data.len() != expected_end {
        return Err(corrupt("snapshot length mismatch or trailing bytes"));
    }
    Ok(DecodedPeripheralSnapshot {
        pending_irqs,
        payload: data[payload_len_end..expected_end].to_vec(),
    })
}

fn parse_optional_irq(args: &[LuaValue]) -> Result<Option<u32>, String> {
    match args.first() {
        None | Some(LuaValue::Nil) => Ok(None),
        Some(LuaValue::Int(val)) => u32::try_from(*val)
            .map(Some)
            .map_err(|err| format!("irq must be a u32: {err}")),
        Some(other) => Err(format!("irq must be an integer, got {}", other.type_name())),
    }
}

struct DrainedIrqCallbacks {
    irqs: Vec<u32>,
    callback: Option<IrqCallback>,
}

fn register_periph_helpers(
    engine: &LuaEngine,
    name: &str,
    base: u64,
    size: u64,
    irq_state: &Arc<Mutex<IrqState>>,
) -> Result<(), LuaError> {
    let st = Arc::clone(irq_state);
    engine.register_module_raw_fn(PERIPH_HOST_MOD, "raise_irq", move |_call, args| {
        let explicit = parse_optional_irq(args)?;
        let mut guard = st
            .lock()
            .map_err(|err| format!("irq state poisoned: {err}"))?;
        let irq = explicit.unwrap_or(guard.default_irq);
        if !guard.pending.contains(&irq) && guard.pending.len() >= MAX_PENDING_IRQS {
            return Err(format!(
                "pending IRQ count exceeded limit of {MAX_PENDING_IRQS}"
            ));
        }
        let _inserted = guard.pending.insert(irq);
        if guard.callback.is_some() && guard.pending_notifications.len() < MAX_PENDING_IRQS {
            guard.pending_notifications.push(irq);
        }
        Ok(Vec::new())
    })?;

    let st = Arc::clone(irq_state);
    engine.register_module_raw_fn(PERIPH_HOST_MOD, "clear_irq", move |_call, args| {
        let explicit = parse_optional_irq(args)?;
        let mut guard = st
            .lock()
            .map_err(|err| format!("irq state poisoned: {err}"))?;
        match explicit {
            Some(irq) => {
                let _removed = guard.pending.remove(&irq);
            }
            None => guard.pending.clear(),
        }
        Ok(Vec::new())
    })?;

    let owned_name = name.to_string();
    engine.register_module_raw_fn(PERIPH_HOST_MOD, "name", move |_call, _args| {
        Ok(vec![LuaValue::Bytes(owned_name.as_bytes().to_vec())])
    })?;

    engine.register_module_raw_fn(PERIPH_HOST_MOD, "base", move |_call, _args| {
        Ok(vec![LuaValue::Int(u64_to_lua_int(base))])
    })?;

    engine.register_module_raw_fn(PERIPH_HOST_MOD, "size", move |_call, _args| {
        Ok(vec![LuaValue::Int(u64_to_lua_int(size))])
    })?;

    engine.exec("raise_irq = periph.raise_irq\nclear_irq = periph.clear_irq\n")?;
    Ok(())
}
