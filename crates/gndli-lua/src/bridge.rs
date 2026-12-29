// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-`unsafe`, panic-safe live bridge exposing `CpuState` and `SoftMmu` as `emu.*` in Lua.
//!
//! `cit-lua` host callbacks require `'static` closures. Rather than holding raw pointers,
//! [`EmuBridgeGuard`] temporarily swaps the caller's live [`CpuState`] and [`SoftMmu`] with
//! cached spare instances into a `Mutex<BridgeSlot>` (zero page copying, $O(1)$ pointer swap),
//! and unconditionally swaps them back on [`EmuBridgeGuard::finish`] or [`Drop`].

use std::sync::{Arc, Mutex};

use cit_lua::{Lua, LuaHostCall, LuaTable, LuaValue, MAX_HOST_STRING_BYTES};
use gndli_core::{Address, AddressSpaceId, Endianness, FastMap, Varnode, new_fast_map};
use gndli_emu::{CpuState, Emulator, MemSnapshot, SoftMmu, Value, read_call_arg, return_from_hook};
use gndli_sleigh::IsaInfo;
use gndli_system::{Chip, CoreIntrospection, CoreResetOptions, RegInit, SecurityState};

pub(crate) use crate::bridge_codec::{SnapReader, write_len_prefixed_str, write_optional_bytes};
use crate::runtime::{LuaError, lua_int_to_u64, map_cit_error, u64_to_lua_int};

pub(crate) const HOST_MOD: &str = "gndli_emu_bridge";
const MAX_SNAPSHOTS_DEFAULT: usize = 64;
const MAX_CACHED_ISAS: usize = 32;
const BYTES_PER_MEM_FUEL: usize = 64;
const MAX_TRACKED_WRITE_RANGES: usize = 64;

/// Captured CoW snapshot of a guest vCPU and its [`SoftMmu`], bound to its ISA layout.
struct BridgeSnapshot {
    isa_key: IsaCacheKey,
    cpu: CpuState,
    mem: MemSnapshot,
}

/// Persistent snapshot store carried across Lua hook/userop invocations.
#[derive(Default)]
pub(crate) struct SnapshotStore {
    entries: FastMap<u64, BridgeSnapshot>,
    next_id: u64,
}

impl SnapshotStore {
    fn take_out(&mut self) -> Self {
        Self {
            entries: core::mem::take(&mut self.entries),
            next_id: self.next_id,
        }
    }

    fn restore_from(&mut self, other: Self) {
        self.entries = other.entries;
        self.next_id = other.next_id;
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.next_id = 0;
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }
}

#[derive(Clone, PartialEq, Eq)]
struct IsaCacheKey {
    language_id: String,
    addr_bits: u32,
    endian: Endianness,
    default_space: AddressSpaceId,
    register_space: AddressSpaceId,
    reg_count: usize,
    space_count: usize,
    user_op_count: usize,
    layout_hash: u64,
    spec_digest: Option<[u8; 32]>,
}

fn fnv1a_update(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    *hash ^= 0xff;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn hash_isa_layout(isa: &IsaInfo) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1a_update(&mut h, isa.language_id.as_bytes());
    fnv1a_update(&mut h, &isa.addr_bits.to_le_bytes());
    fnv1a_update(&mut h, &[isa.endian as u8]);
    fnv1a_update(&mut h, &isa.default_space.0.to_le_bytes());
    fnv1a_update(&mut h, &isa.register_space.0.to_le_bytes());
    fnv1a_update(&mut h, &isa.const_space.0.to_le_bytes());
    for sp in &isa.spaces {
        fnv1a_update(&mut h, &sp.id.0.to_le_bytes());
        fnv1a_update(&mut h, &sp.addr_bytes.to_le_bytes());
        fnv1a_update(&mut h, &[u8::from(sp.big_endian)]);
        fnv1a_update(&mut h, sp.name.as_bytes());
    }
    for reg in isa.registers.all() {
        fnv1a_update(&mut h, reg.name.as_bytes());
        fnv1a_update(&mut h, &reg.offset.to_le_bytes());
        fnv1a_update(&mut h, &reg.size.to_le_bytes());
    }
    for op in &isa.user_ops {
        fnv1a_update(&mut h, op.as_bytes());
    }
    h
}

impl IsaCacheKey {
    fn from_isa(isa: &IsaInfo, spec_digest: Option<[u8; 32]>) -> Self {
        Self {
            language_id: isa.language_id.clone(),
            addr_bits: isa.addr_bits,
            endian: isa.endian,
            default_space: isa.default_space,
            register_space: isa.register_space,
            reg_count: isa.registers.all().len(),
            space_count: isa.spaces.len(),
            user_op_count: isa.user_ops.len(),
            layout_hash: hash_isa_layout(isa),
            spec_digest,
        }
    }
}

struct CachedIsa {
    key: IsaCacheKey,
    isa: IsaInfo,
    varnode_names: FastMap<Varnode, String>,
}

impl CachedIsa {
    fn from_isa(isa: &IsaInfo, spec_digest: Option<[u8; 32]>) -> Self {
        let mut varnode_names = new_fast_map();
        for reg in isa.registers.all() {
            let vn = Varnode {
                space: isa.register_space,
                offset: reg.offset,
                size: reg.size,
            };
            let _prev = varnode_names.insert(vn, reg.name.clone());
        }
        Self {
            key: IsaCacheKey::from_isa(isa, spec_digest),
            isa: isa.clone(),
            varnode_names,
        }
    }
}

/// Guest offset range written via `emu.mem_write` during a single bridged invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WrittenRange {
    pub(crate) start: u64,
    pub(crate) len: u64,
}

struct ActiveEmuState {
    cpu: CpuState,
    mmu: SoftMmu,
    cached_isa: Arc<CachedIsa>,
    default_space: AddressSpaceId,
    initial_pc: Address,
    pc_modified: bool,
    mem_modified: bool,
    requires_full_flush: bool,
    written_ranges: Vec<WrittenRange>,
    args: Vec<u64>,
    arg_values: Vec<Value>,
    arg_varnodes: Vec<Varnode>,
    snapshots: SnapshotStore,
    max_mem_io: usize,
    max_snapshots: usize,
}

#[derive(Default)]
struct BridgeSlot {
    active: Option<ActiveEmuState>,
    spare_cpu: Option<CpuState>,
    spare_mmu: Option<SoftMmu>,
    cached_isa: Option<Arc<CachedIsa>>,
    cached_by_digest: FastMap<[u8; 32], Arc<CachedIsa>>,
}

/// Shared handle to the `emu.*` host bridge installed on a single `LuaEngine`.
pub(crate) struct SharedEmuBridge {
    slot: Arc<Mutex<BridgeSlot>>,
    max_mem_io: usize,
}

/// Per-invocation parameters supplied when activating the `emu.*` bridge.
pub(crate) struct BridgeEnterParams<'a> {
    pub(crate) pc: Address,
    pub(crate) args: &'a [u64],
    pub(crate) arg_values: &'a [Value],
    pub(crate) arg_varnodes: &'a [Varnode],
}

/// Control-flow and memory side effects observed while the `emu.*` bridge was active.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct BridgeExitInfo {
    /// `true` if the callback called `emu.set_pc(...)` or `emu.restore(...)`.
    pub(crate) pc_modified: bool,
    /// `true` if `pc_modified` and the resulting `(space, offset)` differs from the entry PC.
    pub(crate) pc_changed: bool,
    /// Resulting guest address when `pc_modified` is `true`.
    pub(crate) new_pc: Address,
    /// `true` if the callback wrote non-empty bytes via `emu.mem_write` or called `emu.restore`.
    pub(crate) mem_modified: bool,
    /// `true` if `emu.restore` ran (clearing `SoftMmu` SMC logs) or tracked write ranges overflowed.
    pub(crate) requires_full_flush: bool,
    /// Guest ranges written via `emu.mem_write` (bounded by `MAX_TRACKED_WRITE_RANGES`).
    pub(crate) written_ranges: Vec<WrittenRange>,
}

/// Combined Lua return value and control-flow side effects from a bridged call.
pub(crate) struct BridgeCallResult {
    pub(crate) value: LuaValue,
    pub(crate) exit: BridgeExitInfo,
}

enum BridgeTarget<'a> {
    Parts {
        cpu: &'a mut CpuState,
        mmu: &'a mut SoftMmu,
    },
    Emulator(&'a mut Emulator),
}

struct SwappedSpares {
    cpu: CpuState,
    mmu: SoftMmu,
}

struct PreparedSlot {
    cached_isa: Arc<CachedIsa>,
    spare_cpu: CpuState,
    spare_mmu: SoftMmu,
}

impl BridgeTarget<'_> {
    fn swap_back(
        &mut self,
        mut active_cpu: CpuState,
        active_mmu: SoftMmu,
        reset_pc: bool,
    ) -> SwappedSpares {
        match self {
            Self::Parts { cpu, mmu } => SwappedSpares {
                cpu: core::mem::replace(*cpu, active_cpu),
                mmu: core::mem::replace(*mmu, active_mmu),
            },
            Self::Emulator(emu) => {
                let target_pc = active_cpu.pc;
                if reset_pc {
                    // Briefly keep a distinct PC before `set_pc` so `Emulator` clears
                    // `ignore_bp_once` when redirecting control flow.
                    active_cpu.pc = Address::new(target_pc.space, target_pc.offset.wrapping_add(1));
                }
                let spares = SwappedSpares {
                    cpu: core::mem::replace(emu.cpu_mut(), active_cpu),
                    mmu: core::mem::replace(emu.mmu_mut(), active_mmu),
                };
                if reset_pc {
                    emu.set_pc(target_pc);
                }
                spares
            }
        }
    }
}

/// RAII guard restoring swapped `CpuState`, `SoftMmu`, and `SnapshotStore` on exit or panic.
pub(crate) struct EmuBridgeGuard<'a> {
    slot: Arc<Mutex<BridgeSlot>>,
    target: BridgeTarget<'a>,
    snapshots_out: &'a mut SnapshotStore,
    finished: bool,
}

impl<'a> EmuBridgeGuard<'a> {
    pub(crate) fn finish(mut self) -> BridgeExitInfo {
        self.finished = true;
        self.restore_inner()
    }

    fn restore_inner(&mut self) -> BridgeExitInfo {
        let mut guard = match self.slot.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(active) = guard.active.take() else {
            return BridgeExitInfo::default();
        };
        let final_pc = active.cpu.pc;
        let pc_changed = active.pc_modified && final_pc != active.initial_pc;
        let info = BridgeExitInfo {
            pc_modified: active.pc_modified,
            pc_changed,
            new_pc: if active.pc_modified {
                final_pc
            } else {
                active.initial_pc
            },
            mem_modified: active.mem_modified,
            requires_full_flush: active.requires_full_flush,
            written_ranges: active.written_ranges,
        };
        let spares = self.target.swap_back(active.cpu, active.mmu, pc_changed);
        self.snapshots_out.restore_from(active.snapshots);
        guard.spare_cpu = Some(spares.cpu);
        guard.spare_mmu = Some(spares.mmu);
        info
    }
}

impl Drop for EmuBridgeGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            let _info = self.restore_inner();
        }
    }
}

impl SharedEmuBridge {
    pub(crate) fn install(lua: &mut Lua, max_memory_bytes: usize) -> Result<Self, LuaError> {
        let slot = Arc::new(Mutex::new(BridgeSlot::default()));
        let max_mem_io = max_memory_bytes.clamp(1, MAX_HOST_STRING_BYTES);
        register_host_callbacks(lua, &slot)?;
        Ok(Self { slot, max_mem_io })
    }

    pub(crate) fn enter_parts<'a>(
        &self,
        cpu: &'a mut CpuState,
        mmu: &'a mut SoftMmu,
        isa: &IsaInfo,
        snapshots: &'a mut SnapshotStore,
        params: BridgeEnterParams<'_>,
    ) -> Result<EmuBridgeGuard<'a>, LuaError> {
        {
            let mut guard = self
                .slot
                .lock()
                .map_err(|err| LuaError::Poisoned(err.to_string()))?;
            let prepared = prepare_slot_locked(&mut guard, isa, None)?;
            let live_cpu = core::mem::replace(cpu, prepared.spare_cpu);
            let live_mmu = core::mem::replace(mmu, prepared.spare_mmu);
            self.activate_locked(
                &mut guard,
                live_cpu,
                live_mmu,
                prepared.cached_isa,
                snapshots,
                params,
            );
        }
        Ok(EmuBridgeGuard {
            slot: Arc::clone(&self.slot),
            target: BridgeTarget::Parts { cpu, mmu },
            snapshots_out: snapshots,
            finished: false,
        })
    }

    pub(crate) fn enter_emulator<'a>(
        &self,
        emu: &'a mut Emulator,
        snapshots: &'a mut SnapshotStore,
        params: BridgeEnterParams<'_>,
    ) -> Result<EmuBridgeGuard<'a>, LuaError> {
        {
            let mut guard = self
                .slot
                .lock()
                .map_err(|err| LuaError::Poisoned(err.to_string()))?;
            let digest = emu.spec_digest();
            let prepared = prepare_slot_locked(&mut guard, emu.isa_info(), Some(digest))?;
            let live_cpu = core::mem::replace(emu.cpu_mut(), prepared.spare_cpu);
            let live_mmu = core::mem::replace(emu.mmu_mut(), prepared.spare_mmu);
            self.activate_locked(
                &mut guard,
                live_cpu,
                live_mmu,
                prepared.cached_isa,
                snapshots,
                params,
            );
        }
        Ok(EmuBridgeGuard {
            slot: Arc::clone(&self.slot),
            target: BridgeTarget::Emulator(emu),
            snapshots_out: snapshots,
            finished: false,
        })
    }

    fn activate_locked(
        &self,
        guard: &mut BridgeSlot,
        cpu: CpuState,
        mmu: SoftMmu,
        cached_isa: Arc<CachedIsa>,
        snapshots: &mut SnapshotStore,
        params: BridgeEnterParams<'_>,
    ) {
        guard.active = Some(ActiveEmuState {
            cpu,
            mmu,
            default_space: cached_isa.isa.default_space,
            cached_isa,
            initial_pc: params.pc,
            pc_modified: false,
            mem_modified: false,
            requires_full_flush: false,
            written_ranges: Vec::new(),
            args: params.args.to_vec(),
            arg_values: params.arg_values.to_vec(),
            arg_varnodes: params.arg_varnodes.to_vec(),
            snapshots: snapshots.take_out(),
            max_mem_io: self.max_mem_io,
            max_snapshots: MAX_SNAPSHOTS_DEFAULT,
        });
    }
}

fn prepare_slot_locked(
    guard: &mut BridgeSlot,
    isa: &IsaInfo,
    spec_digest: Option<[u8; 32]>,
) -> Result<PreparedSlot, LuaError> {
    if guard.active.is_some() {
        return Err(LuaError::Runtime(
            "re-entrant emulator bridge activation is not permitted".to_string(),
        ));
    }
    let cached_isa = if let Some(digest) = spec_digest {
        if let Some(existing) = &guard.cached_isa
            && existing.key.spec_digest == Some(digest)
        {
            Arc::clone(existing)
        } else if let Some(existing) = guard.cached_by_digest.get(&digest) {
            let hit = Arc::clone(existing);
            guard.cached_isa = Some(Arc::clone(&hit));
            hit
        } else {
            let built = Arc::new(CachedIsa::from_isa(isa, Some(digest)));
            if guard.cached_by_digest.len() >= MAX_CACHED_ISAS {
                guard.cached_by_digest.clear();
            }
            let _prev = guard.cached_by_digest.insert(digest, Arc::clone(&built));
            guard.cached_isa = Some(Arc::clone(&built));
            built
        }
    } else {
        let key = IsaCacheKey::from_isa(isa, None);
        match &guard.cached_isa {
            Some(existing) if existing.key == key => Arc::clone(existing),
            Some(_) | None => {
                let fresh = Arc::new(CachedIsa::from_isa(isa, None));
                guard.cached_isa = Some(Arc::clone(&fresh));
                fresh
            }
        }
    };
    let spare_cpu = guard.spare_cpu.take().unwrap_or_else(|| CpuState::new(isa));
    let spare_mmu = guard.spare_mmu.take().unwrap_or_default();
    Ok(PreparedSlot {
        cached_isa,
        spare_cpu,
        spare_mmu,
    })
}

fn with_active<T>(
    slot: &Arc<Mutex<BridgeSlot>>,
    f: impl FnOnce(&mut ActiveEmuState) -> Result<T, String>,
) -> Result<T, String> {
    let mut guard = slot
        .lock()
        .map_err(|err| format!("emulator bridge poisoned: {err}"))?;
    let active = guard
        .active
        .as_mut()
        .ok_or_else(|| "emu bridge is only active inside a callback".to_string())?;
    f(active)
}

fn expect_str<'a>(args: &'a [LuaValue], idx: usize, name: &str) -> Result<&'a str, String> {
    match args.get(idx) {
        Some(LuaValue::Bytes(bytes)) => {
            std::str::from_utf8(bytes).map_err(|err| format!("{name} must be UTF-8: {err}"))
        }
        Some(other) => Err(format!(
            "{name} must be a string, got {}",
            other.type_name()
        )),
        None => Err(format!("missing required argument `{name}`")),
    }
}

fn expect_bytes<'a>(args: &'a [LuaValue], idx: usize, name: &str) -> Result<&'a [u8], String> {
    match args.get(idx) {
        Some(LuaValue::Bytes(bytes)) => Ok(bytes.as_slice()),
        Some(other) => Err(format!(
            "{name} must be a byte string, got {}",
            other.type_name()
        )),
        None => Err(format!("missing required argument `{name}`")),
    }
}

fn expect_i64(args: &[LuaValue], idx: usize, name: &str) -> Result<i64, String> {
    match args.get(idx) {
        Some(LuaValue::Int(val)) => Ok(*val),
        Some(other) => Err(format!(
            "{name} must be an integer, got {}",
            other.type_name()
        )),
        None => Err(format!("missing required argument `{name}`")),
    }
}

fn charge_bytes_fuel(call: &mut LuaHostCall<'_>, len: usize) -> Result<(), String> {
    let units = (len / BYTES_PER_MEM_FUEL).saturating_add(1);
    let cost = u32::try_from(units).unwrap_or(u32::MAX);
    call.charge_fuel(cost)
}

fn register_host_callbacks(lua: &mut Lua, slot: &Arc<Mutex<BridgeSlot>>) -> Result<(), LuaError> {
    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "reg_read", move |_call, args| {
            let name = expect_str(args, 0, "name")?;
            with_active(&s, |st| {
                let val = st
                    .cpu
                    .get_reg(&st.cached_isa.isa, name)
                    .map_err(|err| err.to_string())?;
                Ok(vec![LuaValue::Int(u64_to_lua_int(val as u64))])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "reg_write", move |_call, args| {
            let name = expect_str(args, 0, "name")?;
            let val = lua_int_to_u64(expect_i64(args, 1, "val")?);
            with_active(&s, |st| {
                st.cpu
                    .set_reg(&st.cached_isa.isa, name, u128::from(val))
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "reg_read_bytes", move |_call, args| {
            let name = expect_str(args, 0, "name")?;
            with_active(&s, |st| {
                let vn = st
                    .cached_isa
                    .isa
                    .registers
                    .varnode_by_name(name)
                    .ok_or_else(|| format!("unknown register `{name}`"))?;
                let val = st.cpu.read_varnode(vn).map_err(|err| err.to_string())?;
                Ok(vec![LuaValue::Bytes(val.as_le_bytes().to_vec())])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "reg_write_bytes", move |_call, args| {
            let name = expect_str(args, 0, "name")?;
            let raw = expect_bytes(args, 1, "bytes")?;
            with_active(&s, |st| {
                let vn = st
                    .cached_isa
                    .isa
                    .registers
                    .varnode_by_name(name)
                    .ok_or_else(|| format!("unknown register `{name}`"))?;
                if raw.len() != vn.size as usize {
                    return Err(format!(
                        "reg_write_bytes length {} does not match register `{name}` width {} byte(s)",
                        raw.len(),
                        vn.size
                    ));
                }
                let val = Value::from_le_bytes(raw).map_err(|err| err.to_string())?;
                st.cpu
                    .write_varnode(vn, &val)
                    .map_err(|err| err.to_string())?;
                Ok(Vec::new())
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "mem_read", move |call, args| {
            let addr = lua_int_to_u64(expect_i64(args, 0, "addr")?);
            let raw_len = expect_i64(args, 1, "len")?;
            let len = usize::try_from(raw_len)
                .map_err(|err| format!("len must be non-negative: {err}"))?;
            charge_bytes_fuel(call, len)?;
            with_active(&s, |st| {
                if len > st.max_mem_io {
                    return Err(format!(
                        "mem_read length {len} exceeds limit of {} byte(s)",
                        st.max_mem_io
                    ));
                }
                let mut buf = vec![0u8; len];
                st.mmu
                    .read_bytes(Address::new(st.default_space, addr), &mut buf)
                    .map_err(|fault| fault.to_string())?;
                Ok(vec![LuaValue::Bytes(buf)])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "mem_write", move |call, args| {
            let addr = lua_int_to_u64(expect_i64(args, 0, "addr")?);
            let data = expect_bytes(args, 1, "bytes")?;
            charge_bytes_fuel(call, data.len())?;
            with_active(&s, |st| {
                if data.len() > st.max_mem_io {
                    return Err(format!(
                        "mem_write length {} exceeds limit of {} byte(s)",
                        data.len(),
                        st.max_mem_io
                    ));
                }
                st.mmu
                    .write_bytes(Address::new(st.default_space, addr), data)
                    .map_err(|fault| fault.to_string())?;
                if !data.is_empty() {
                    st.mem_modified = true;
                    if st.written_ranges.len() < MAX_TRACKED_WRITE_RANGES {
                        st.written_ranges.push(WrittenRange {
                            start: addr,
                            len: data.len() as u64,
                        });
                    } else {
                        st.requires_full_flush = true;
                    }
                }
                Ok(Vec::new())
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "pc", move |_call, _args| {
            with_active(&s, |st| {
                Ok(vec![LuaValue::Int(u64_to_lua_int(st.cpu.pc.offset))])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "set_pc", move |_call, args| {
            let addr = lua_int_to_u64(expect_i64(args, 0, "addr")?);
            with_active(&s, |st| {
                st.cpu.pc = Address::new(st.cpu.pc.space, addr);
                st.cpu.sync_pc_to_reg();
                st.pc_modified = true;
                Ok(Vec::new())
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "icount", move |_call, _args| {
            with_active(&s, |st| {
                Ok(vec![LuaValue::Int(u64_to_lua_int(st.cpu.icount))])
            })
        })
        .map_err(map_cit_error)?;

    register_arg_and_snapshot_callbacks(lua, slot)
}

fn register_arg_and_snapshot_callbacks(
    lua: &mut Lua,
    slot: &Arc<Mutex<BridgeSlot>>,
) -> Result<(), LuaError> {
    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "arg", move |_call, args| {
            let index = expect_i64(args, 0, "index")?;
            with_active(&s, |st| {
                if index < 1 {
                    return Ok(vec![LuaValue::Nil]);
                }
                let zero_based = usize::try_from(index - 1).unwrap_or(usize::MAX);
                match st.args.get(zero_based).copied() {
                    Some(val) => Ok(vec![LuaValue::Int(u64_to_lua_int(val))]),
                    None => Ok(vec![LuaValue::Nil]),
                }
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "arg_bytes", move |_call, args| {
            let index = expect_i64(args, 0, "index")?;
            with_active(&s, |st| {
                if index < 1 {
                    return Ok(vec![LuaValue::Nil]);
                }
                let zero_based = usize::try_from(index - 1).unwrap_or(usize::MAX);
                if let Some(val) = st.arg_values.get(zero_based) {
                    return Ok(vec![LuaValue::Bytes(val.as_le_bytes().to_vec())]);
                }
                match st.args.get(zero_based).copied() {
                    Some(val) => Ok(vec![LuaValue::Bytes(val.to_le_bytes().to_vec())]),
                    None => Ok(vec![LuaValue::Nil]),
                }
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "call_arg", move |_call, args| {
            let raw_idx = expect_i64(args, 0, "index")?;
            let idx = usize::try_from(raw_idx)
                .map_err(|err| format!("call_arg index must be non-negative: {err}"))?;
            with_active(&s, |st| {
                let val = read_call_arg(&st.cpu, &mut st.mmu, &st.cached_isa.isa, idx)
                    .map_err(|exit| format!("{exit:?}"))?;
                Ok(vec![LuaValue::Int(u64_to_lua_int(val))])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "return_from_hook", move |_call, args| {
            let ret_val = match args.first() {
                None | Some(LuaValue::Nil) => None,
                Some(LuaValue::Int(v)) => Some(lua_int_to_u64(*v)),
                Some(other) => {
                    return Err(format!(
                        "return_from_hook value must be an integer or nil, got {}",
                        other.type_name()
                    ));
                }
            };
            with_active(&s, |st| {
                let target =
                    return_from_hook(&mut st.cpu, &mut st.mmu, &st.cached_isa.isa, ret_val)
                        .map_err(|exit| format!("{exit:?}"))?;
                st.cpu.sync_pc_to_reg();
                st.pc_modified = true;
                Ok(vec![LuaValue::Int(u64_to_lua_int(target.offset))])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "args_table", move |_call, _args| {
            with_active(&s, |st| {
                let mut tbl = LuaTable::with_capacity(st.args.len(), 0);
                for &val in &st.args {
                    let _t = tbl
                        .push(u64_to_lua_int(val))
                        .map_err(|err| err.to_string())?;
                }
                Ok(vec![tbl.into_value()])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "arg_varnode", move |_call, args| {
            let index = expect_i64(args, 0, "index")?;
            with_active(&s, |st| {
                if index < 1 {
                    return Ok(vec![LuaValue::Nil]);
                }
                let zero_based = usize::try_from(index - 1).unwrap_or(usize::MAX);
                let Some(&vn) = st.arg_varnodes.get(zero_based) else {
                    return Ok(vec![LuaValue::Nil]);
                };
                let mut tbl = LuaTable::with_capacity(0, 5);
                let _t = tbl
                    .set("space", i64::from(vn.space.0))
                    .map_err(|err| err.to_string())?;
                let _t = tbl
                    .set("offset", u64_to_lua_int(vn.offset))
                    .map_err(|err| err.to_string())?;
                let _t = tbl
                    .set("size", i64::from(vn.size))
                    .map_err(|err| err.to_string())?;
                if let Some(sp) = st.cached_isa.isa.space(vn.space) {
                    let _t = tbl
                        .set("space_name", sp.name.clone())
                        .map_err(|err| err.to_string())?;
                }
                if let Some(reg_name) = st.cached_isa.varnode_names.get(&vn) {
                    let _t = tbl
                        .set("reg_name", reg_name.clone())
                        .map_err(|err| err.to_string())?;
                }
                Ok(vec![tbl.into_value()])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "snapshot", move |call, _args| {
            call.charge_fuel(8)?;
            with_active(&s, |st| {
                if st.snapshots.entries.len() >= st.max_snapshots {
                    return Err(format!("snapshot limit of {} reached", st.max_snapshots));
                }
                let next = st.snapshots.next_id.saturating_add(1);
                st.snapshots.next_id = next;
                let snap = BridgeSnapshot {
                    isa_key: st.cached_isa.key.clone(),
                    cpu: st.cpu.clone(),
                    mem: st.mmu.snapshot(),
                };
                let _prev = st.snapshots.entries.insert(next, snap);
                Ok(vec![LuaValue::Int(u64_to_lua_int(next))])
            })
        })
        .map_err(map_cit_error)?;

    let s = Arc::clone(slot);
    let _vm = lua
        .register_raw_module_fn(HOST_MOD, "restore", move |call, args| {
            call.charge_fuel(8)?;
            let id = lua_int_to_u64(expect_i64(args, 0, "snapshot_id")?);
            with_active(&s, |st| {
                let snap = st
                    .snapshots
                    .entries
                    .get(&id)
                    .ok_or_else(|| format!("unknown snapshot id {id}"))?;
                if snap.isa_key != st.cached_isa.key {
                    return Err(format!(
                        "cannot restore snapshot {id}: ISA mismatch (snapshot `{}`, active `{}`)",
                        snap.isa_key.language_id, st.cached_isa.key.language_id
                    ));
                }
                st.cpu = snap.cpu.clone();
                st.mmu.restore(&snap.mem);
                st.pc_modified = true;
                st.mem_modified = true;
                st.requires_full_flush = true;
                Ok(vec![LuaValue::Bool(true)])
            })
        })
        .map_err(map_cit_error)?;

    Ok(())
}

/// Convert a [`CoreIntrospection`] report into a deterministic, sandboxed [`LuaTable`].
pub fn core_introspection_to_lua(info: &CoreIntrospection) -> Result<LuaTable, LuaError> {
    let mut tbl = LuaTable::with_capacity(0, 18);
    let _t = tbl.set("id", i64::from(info.id.0)).map_err(map_cit_error)?;
    let _t = tbl.set("name", info.name.as_str()).map_err(map_cit_error)?;
    let _t = tbl
        .set("arch", format!("{:?}", info.arch))
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("pc", u64_to_lua_int(info.pc))
        .map_err(map_cit_error)?;
    if let Some(sp) = info.sp {
        let _t = tbl.set("sp", u64_to_lua_int(sp)).map_err(map_cit_error)?;
    }
    let _t = tbl
        .set("icount", u64_to_lua_int(info.icount))
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("cycles", u64_to_lua_int(info.cycles))
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("priv_level", i64::from(info.priv_level))
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("security", info.security.to_string())
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("mmu_mode", i64::from(info.mmu_mode.0))
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("paging_enabled", info.paging_enabled)
        .map_err(map_cit_error)?;
    let _t = tbl.set("halted", info.halted).map_err(map_cit_error)?;
    let _t = tbl
        .set("waiting_for_irq", info.waiting_for_irq)
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("irq_count", u64_to_lua_int(info.irq_count))
        .map_err(map_cit_error)?;
    if let Some(irq) = info.last_delivered_irq {
        let _t = tbl
            .set("last_delivered_irq", i64::from(irq))
            .map_err(map_cit_error)?;
    }
    let _t = tbl
        .set("fidelity_valid_for_poc", info.fidelity_valid_for_poc)
        .map_err(map_cit_error)?;
    let _t = tbl
        .set("ttd_supported", info.ttd_supported)
        .map_err(map_cit_error)?;
    let mut regs = LuaTable::with_capacity(0, info.registers.len());
    for (name, &val) in &info.registers {
        let _r = regs
            .set(name.as_str(), u64_to_lua_int(val as u64))
            .map_err(map_cit_error)?;
    }
    let _t = tbl
        .set("registers", regs.into_value())
        .map_err(map_cit_error)?;
    Ok(tbl)
}

/// Collect a [`Chip`]'s [`CoreIntrospection`] report directly as a [`LuaTable`].
pub fn introspect_chip_to_lua(chip: &Chip, reg_names: &[&str]) -> Result<LuaTable, LuaError> {
    let info = chip.introspect(reg_names);
    core_introspection_to_lua(&info)
}

fn parse_security_state(label: &str) -> Result<SecurityState, LuaError> {
    match label.trim().to_ascii_lowercase().as_str() {
        "ns" | "nonsecure" | "non_secure" => Ok(SecurityState::NonSecure),
        "s" | "secure" => Ok(SecurityState::Secure),
        "root" => Ok(SecurityState::Root),
        "realm" => Ok(SecurityState::Realm),
        other => {
            if let Some(inner) = other.strip_prefix("td(").and_then(|s| s.strip_suffix(')')) {
                let id: u16 = inner.parse().map_err(|err| {
                    LuaError::InvalidConfig(format!("invalid TrustDomain id `{label}`: {err}"))
                })?;
                return Ok(SecurityState::TrustDomain(id));
            }
            Err(LuaError::InvalidConfig(format!(
                "unknown security state `{label}` (expected NS, S, Root, Realm, or TD(id))"
            )))
        }
    }
}

/// Parse a [`LuaTable`] into [`CoreResetOptions`].
///
/// Recognized optional keys (defaulting to [`CoreResetOptions::default`] when omitted):
/// - `entry_pc`: integer
/// - `clear_registers`: boolean
/// - `reset_peripherals`: boolean
/// - `flush_jit`: boolean
/// - `reset_security`: string (`"NS"`, `"S"`, `"Root"`, `"Realm"`, `"TD(id)"`)
/// - `reset_priv_level`: integer (`0..=3`)
/// - `init_regs`: table mapping register name -> integer value (sorted deterministically)
pub fn core_reset_options_from_lua(tbl: &LuaTable) -> Result<CoreResetOptions, LuaError> {
    let mut opts = CoreResetOptions::default();
    if let Some(val) = tbl.raw_get("entry_pc").map_err(map_cit_error)? {
        let pc = val.as_i64().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "entry_pc must be an integer, got {}",
                val.type_name()
            ))
        })?;
        opts.entry_pc = Some(lua_int_to_u64(pc));
    }
    if let Some(val) = tbl.raw_get("clear_registers").map_err(map_cit_error)? {
        opts.clear_registers = val.as_bool().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "clear_registers must be a boolean, got {}",
                val.type_name()
            ))
        })?;
    }
    if let Some(val) = tbl.raw_get("reset_peripherals").map_err(map_cit_error)? {
        opts.reset_peripherals = val.as_bool().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "reset_peripherals must be a boolean, got {}",
                val.type_name()
            ))
        })?;
    }
    if let Some(val) = tbl.raw_get("flush_jit").map_err(map_cit_error)? {
        opts.flush_jit = val.as_bool().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "flush_jit must be a boolean, got {}",
                val.type_name()
            ))
        })?;
    }
    if let Some(val) = tbl.raw_get("reset_security").map_err(map_cit_error)? {
        let label = val.as_str().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "reset_security must be a string, got {}",
                val.type_name()
            ))
        })?;
        opts.reset_security = Some(parse_security_state(label)?);
    }
    if let Some(val) = tbl.raw_get("reset_priv_level").map_err(map_cit_error)? {
        let raw = val.as_i64().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "reset_priv_level must be an integer, got {}",
                val.type_name()
            ))
        })?;
        if !(0..=3).contains(&raw) {
            return Err(LuaError::InvalidConfig(format!(
                "reset_priv_level must be in 0..=3, got {raw}"
            )));
        }
        opts.reset_priv_level = Some(Some(raw as u8));
    }
    if let Some(val) = tbl.raw_get("init_regs").map_err(map_cit_error)? {
        let regs_tbl = val.as_table().ok_or_else(|| {
            LuaError::InvalidConfig(format!(
                "init_regs must be a table, got {}",
                val.type_name()
            ))
        })?;
        let mut sorted = std::collections::BTreeMap::new();
        for (k, v) in regs_tbl.map_slice() {
            let rname = k.as_str().ok_or_else(|| {
                LuaError::InvalidConfig(format!(
                    "init_regs key must be a string, got {}",
                    k.type_name()
                ))
            })?;
            let rval = v.as_i64().ok_or_else(|| {
                LuaError::InvalidConfig(format!(
                    "init_regs[`{rname}`] must be an integer, got {}",
                    v.type_name()
                ))
            })?;
            let _prev = sorted.insert(rname.to_string(), u128::from(lua_int_to_u64(rval)));
        }
        opts.init_regs = sorted
            .into_iter()
            .map(|(name, value)| RegInit { name, value })
            .collect();
    }
    Ok(opts)
}

/// Reset `chip` using options decoded from a [`LuaTable`].
pub fn reset_chip_from_lua(chip: &mut Chip, opts_table: &LuaTable) -> Result<(), LuaError> {
    let opts = core_reset_options_from_lua(opts_table)?;
    chip.reset_core(&opts)
        .map_err(|err| LuaError::Runtime(format!("chip reset failed: {err}")))
}
