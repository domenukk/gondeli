// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sandboxed Lua 5.4 guest-hooking bridge for user-mode (`LinuxUserEnv`) and untrusted execution.
//!
//! Connects a single [`LuaEngine`] (constructed via [`LuaSandbox::secure`] in safe mode) to:
//! - [`gndli_emu::SyscallHook`] (`on_syscall`, `on_syscall_exit`, `on_mock_net`)
//! - [`LuaCodeInjector`] (`on_insn`, `on_edge`, `on_mem_read`, `on_mem_write`, `on_fault`)
//! - `LuaHookRegistry` (`on_block`, `gndli.hook_addr`, `gndli.hook_range`, `gndli.hook_block`)
//!
//! All callbacks share the same fuel- and memory-bounded Lua VM, allowing sandboxed scripts to
//! inspect/mutate guest registers and memory, spoof syscall returns or arguments, and inject
//! deterministic mock-socket replies with zero host side-effects.

use std::fmt;
use std::sync::{Arc, Mutex};

use cit_lua::{ExecutionMode, LuaMultiValue, LuaValue};
use gndli_core::Address;
use gndli_emu::{
    CpuState, MockNetAction, MockNetEvent, MockSockAddr, SharedSyscallHook, SoftMmu, SyscallEvent,
    SyscallHook, SyscallHookAction,
};
use gndli_sleigh::IsaInfo;

use crate::bridge::SnapshotStore;
use crate::hooks_adapters::LuaCodeInjector;
use crate::runtime::{
    EmuCallRequest, HandlerSlot, LuaEngine, LuaError, LuaTelemetry, u64_to_lua_int,
};
use crate::runtime_sandbox::{DecodedSyscallSentinel, decode_syscall_table};
use crate::sandbox::LuaSandbox;

const GUEST_SYSCALL_ENTER_SLOT: &str = "guest_syscall_enter";
const GUEST_SYSCALL_EXIT_SLOT: &str = "guest_syscall_exit";
const MAX_LUA_INJECT_RECV_BYTES: usize = 1024 * 1024;

/// Sandboxed Lua guest-hook bridge implementing [`SyscallHook`] over a shared [`LuaEngine`].
///
/// Supported top-level Lua callbacks:
/// - `on_syscall(emu, ev)`: inspect/modify guest regs/memory via `emu` and return `nil`/`true`
///   (continue), an integer (override syscall return), `{ return_val = N }`,
///   `{ override_args = {a0, ...} }`, `{ abort = "reason" }`, or `false` (abort).
/// - `on_syscall_exit(emu, ev, ret)`: inspect post-syscall state and optionally return a new
///   integer result (or `{ return_val = N }`).
/// - `on_mock_net(ev)`: intercept `--net mock` socket operations and return `nil`/`true`
///   (continue), a byte string or `{ inject_recv = bytes }`, an integer or `{ errno = -E }`,
///   or `{ abort = "reason" }`.
/// - Passive [`LuaCodeInjector`] callbacks (`on_insn`, `on_edge`, `on_mem_read`, `on_mem_write`,
///   `on_fault`) via [`Self::build_code_injector`].
pub struct LuaGuestHookBridge {
    engine: Arc<LuaEngine>,
    enter_slot: Option<HandlerSlot>,
    exit_slot: Option<HandlerSlot>,
    has_on_mock_net: bool,
    has_on_block: bool,
    snapshots: SnapshotStore,
    last_error: Arc<Mutex<Option<String>>>,
}

impl fmt::Debug for LuaGuestHookBridge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaGuestHookBridge")
            .field("engine", &self.engine)
            .field("has_on_syscall", &self.enter_slot.is_some())
            .field("has_on_syscall_exit", &self.exit_slot.is_some())
            .field("has_on_mock_net", &self.has_on_mock_net)
            .field("has_on_block", &self.has_on_block)
            .finish()
    }
}

impl LuaGuestHookBridge {
    /// Build a [`LuaGuestHookBridge`] strictly confined by [`LuaSandbox`].
    pub fn from_sandbox(sandbox: &LuaSandbox, source: &str) -> Result<Self, LuaError> {
        LuaSandbox::validate_source(source)?;
        let engine = Arc::new(sandbox.build_engine()?);
        engine.exec(source)?;
        Self::from_engine(engine)
    }

    /// Wrap an already-loaded [`LuaEngine`] in a [`LuaGuestHookBridge`].
    pub fn from_engine(engine: Arc<LuaEngine>) -> Result<Self, LuaError> {
        let _bridge = engine.ensure_emu_bridge()?;
        let enter_slot = if engine.has_function("on_syscall")? {
            Some(engine.compile_handler_slot(
                GUEST_SYSCALL_ENTER_SLOT,
                "return function(emu, ev) return on_syscall(emu, ev) end",
            )?)
        } else {
            None
        };
        let exit_slot = if engine.has_function("on_syscall_exit")? {
            Some(engine.compile_handler_slot(
                GUEST_SYSCALL_EXIT_SLOT,
                "return function(emu, ev, ret) return on_syscall_exit(emu, ev, ret) end",
            )?)
        } else {
            None
        };
        let has_on_mock_net = engine.has_function("on_mock_net")?;
        let has_on_block = engine.has_function("on_block")?;
        Ok(Self {
            engine,
            enter_slot,
            exit_slot,
            has_on_mock_net,
            has_on_block,
            snapshots: SnapshotStore::default(),
            last_error: Arc::new(Mutex::new(None)),
        })
    }

    /// Borrow the underlying shared [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Return `true` if `on_syscall`, `on_syscall_exit`, or `on_mock_net` is defined.
    #[must_use]
    pub const fn has_syscall_or_net_hooks(&self) -> bool {
        self.enter_slot.is_some() || self.exit_slot.is_some() || self.has_on_mock_net
    }

    /// Return `true` if `on_syscall` is defined.
    #[must_use]
    pub const fn has_on_syscall(&self) -> bool {
        self.enter_slot.is_some()
    }

    /// Return `true` if `on_mock_net` is defined.
    #[must_use]
    pub const fn has_on_mock_net(&self) -> bool {
        self.has_on_mock_net
    }

    /// Return `true` if global `on_block` is defined.
    #[must_use]
    pub const fn has_on_block(&self) -> bool {
        self.has_on_block
    }

    /// Build a passive [`LuaCodeInjector`] sharing this bridge's [`LuaEngine`] when any of
    /// `on_insn`, `on_edge`, `on_mem_read`, `on_mem_write`, or `on_fault` is defined.
    ///
    /// Configures `with_trap_on_error(true)` so runaway or failing Lua hooks halt the guest
    /// immediately instead of silently continuing.
    pub fn build_code_injector(&self) -> Result<Option<LuaCodeInjector>, LuaError> {
        let injector =
            LuaCodeInjector::from_engine(Arc::clone(&self.engine))?.with_trap_on_error(true);
        Ok(injector.has_any().then_some(injector))
    }

    /// Wrap this bridge in a [`SharedSyscallHook`] suitable for `LinuxUserEnv::set_syscall_hook`.
    #[must_use]
    pub fn into_shared_hook(self) -> SharedSyscallHook {
        Arc::new(Mutex::new(self))
    }

    /// Drain captured `print(...)` output from the underlying [`LuaEngine`].
    pub fn take_output(&self) -> Result<String, LuaError> {
        self.engine.take_output()
    }

    /// Return cumulative execution telemetry for the underlying [`LuaEngine`].
    #[must_use]
    pub fn telemetry(&self) -> LuaTelemetry {
        self.engine.telemetry()
    }

    /// Return the active `cit-lua` execution mode.
    pub fn execution_mode(&self) -> Result<ExecutionMode, LuaError> {
        self.engine.execution_mode()
    }

    /// Return the most recent hook error recorded by this bridge, if any.
    pub fn last_error(&self) -> Option<String> {
        match self.last_error.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn record_error(&self, msg: String) {
        let mut guard = match self.last_error.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(msg);
    }
}

fn kv_int(key: &str, val: i64) -> (LuaValue, LuaValue) {
    (LuaValue::Bytes(key.as_bytes().to_vec()), LuaValue::Int(val))
}

fn kv_str(key: &str, val: &str) -> (LuaValue, LuaValue) {
    (
        LuaValue::Bytes(key.as_bytes().to_vec()),
        LuaValue::Bytes(val.as_bytes().to_vec()),
    )
}

fn kv_bytes(key: &str, val: &[u8]) -> (LuaValue, LuaValue) {
    (
        LuaValue::Bytes(key.as_bytes().to_vec()),
        LuaValue::Bytes(val.to_vec()),
    )
}

fn syscall_event_to_lua(event: &SyscallEvent) -> LuaValue {
    let args_array: Vec<LuaValue> = event
        .args
        .iter()
        .map(|&a| LuaValue::Int(u64_to_lua_int(a)))
        .collect();
    let arch_str = format!("{}", event.arch);
    let map = vec![
        kv_int("pid", i64::from(event.pid)),
        kv_int("tid", i64::from(event.tid)),
        kv_int("pc", u64_to_lua_int(event.pc)),
        kv_str("arch", &arch_str),
        kv_int("num", u64_to_lua_int(event.num)),
        kv_str("name", &event.name),
        (
            LuaValue::Bytes(b"args".to_vec()),
            LuaValue::Table {
                array: args_array,
                map: Vec::new(),
            },
        ),
    ];
    LuaValue::Table {
        array: Vec::new(),
        map,
    }
}

fn format_sock_addr(addr: &MockSockAddr) -> (&'static str, String, Option<u16>) {
    match addr {
        MockSockAddr::Ipv4 { ip, port } => (
            "ipv4",
            format!("{}.{}.{}.{}:{port}", ip[0], ip[1], ip[2], ip[3]),
            Some(*port),
        ),
        MockSockAddr::Ipv6 { ip, port } => {
            let mut segs = [0u16; 8];
            for (i, slot) in segs.iter_mut().enumerate() {
                *slot = u16::from_be_bytes([ip[i * 2], ip[i * 2 + 1]]);
            }
            let rendered = format!(
                "[{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}:{:x}]:{port}",
                segs[0], segs[1], segs[2], segs[3], segs[4], segs[5], segs[6], segs[7]
            );
            ("ipv6", rendered, Some(*port))
        }
        MockSockAddr::Unix { path } => ("unix", path.clone(), None),
        MockSockAddr::Unspecified => ("unspecified", String::new(), None),
    }
}

fn push_addr_fields(map: &mut Vec<(LuaValue, LuaValue)>, key: &str, addr: &MockSockAddr) {
    let (family, rendered, port) = format_sock_addr(addr);
    map.push(kv_str("family", family));
    map.push(kv_str(key, &rendered));
    if let Some(p) = port {
        map.push(kv_int("port", i64::from(p)));
    }
}

fn mock_net_event_to_lua(event: &MockNetEvent) -> LuaValue {
    let mut map = Vec::new();
    match event {
        MockNetEvent::Socket {
            fd,
            domain,
            sock_type,
            protocol,
        } => {
            map.push(kv_str("op", "socket"));
            map.push(kv_int("fd", i64::from(*fd)));
            map.push(kv_int("domain", i64::from(*domain)));
            map.push(kv_int("sock_type", i64::from(*sock_type)));
            map.push(kv_int("protocol", i64::from(*protocol)));
        }
        MockNetEvent::Bind { fd, addr } => {
            map.push(kv_str("op", "bind"));
            map.push(kv_int("fd", i64::from(*fd)));
            push_addr_fields(&mut map, "addr", addr);
        }
        MockNetEvent::Listen { fd, backlog } => {
            map.push(kv_str("op", "listen"));
            map.push(kv_int("fd", i64::from(*fd)));
            map.push(kv_int("backlog", i64::from(*backlog)));
        }
        MockNetEvent::Accept {
            listen_fd,
            client_fd,
            peer,
        } => {
            map.push(kv_str("op", "accept"));
            map.push(kv_int("fd", i64::from(*client_fd)));
            map.push(kv_int("listen_fd", i64::from(*listen_fd)));
            map.push(kv_int("client_fd", i64::from(*client_fd)));
            push_addr_fields(&mut map, "peer", peer);
        }
        MockNetEvent::Connect { fd, addr } => {
            map.push(kv_str("op", "connect"));
            map.push(kv_int("fd", i64::from(*fd)));
            push_addr_fields(&mut map, "addr", addr);
        }
        MockNetEvent::Send { fd, peer, data } => {
            map.push(kv_str("op", "send"));
            map.push(kv_int("fd", i64::from(*fd)));
            if let Some(p) = peer {
                push_addr_fields(&mut map, "peer", p);
            }
            map.push(kv_bytes("data", data));
        }
        MockNetEvent::Recv { fd, peer, max_len } => {
            map.push(kv_str("op", "recv"));
            map.push(kv_int("fd", i64::from(*fd)));
            if let Some(p) = peer {
                push_addr_fields(&mut map, "peer", p);
            }
            map.push(kv_int("max_len", u64_to_lua_int(*max_len as u64)));
        }
        MockNetEvent::Shutdown { fd, how } => {
            map.push(kv_str("op", "shutdown"));
            map.push(kv_int("fd", i64::from(*fd)));
            map.push(kv_int("how", i64::from(*how)));
        }
        MockNetEvent::Close { fd } => {
            map.push(kv_str("op", "close"));
            map.push(kv_int("fd", i64::from(*fd)));
        }
    }
    LuaValue::Table {
        array: Vec::new(),
        map,
    }
}

fn find_field<'a>(map: &'a [(LuaValue, LuaValue)], key: &[u8]) -> Option<&'a LuaValue> {
    map.iter().find_map(|(k, v)| match k {
        LuaValue::Bytes(kb) if kb.as_slice() == key => Some(v),
        _ => None,
    })
}

fn decode_syscall_enter_value(
    value: &LuaValue,
    orig_args: &[u64; 6],
) -> Result<SyscallHookAction, String> {
    if let Some(sentinel) = decode_syscall_table(value) {
        return match sentinel {
            Ok(DecodedSyscallSentinel::Continue | DecodedSyscallSentinel::Unhandled) => {
                Ok(SyscallHookAction::Continue)
            }
            Ok(DecodedSyscallSentinel::Halt) => Ok(SyscallHookAction::Abort(
                "halted by Lua on_syscall".to_string(),
            )),
            Ok(DecodedSyscallSentinel::Exit(code)) => Ok(SyscallHookAction::Abort(format!(
                "Lua on_syscall requested exit({code})"
            ))),
            Err(msg) => Err(msg),
        };
    }
    match value {
        LuaValue::Nil | LuaValue::Bool(true) => Ok(SyscallHookAction::Continue),
        LuaValue::Bool(false) => Ok(SyscallHookAction::Abort(
            "stopped by Lua on_syscall".to_string(),
        )),
        LuaValue::Int(ret) => Ok(SyscallHookAction::OverrideReturn(*ret)),
        LuaValue::Table { map, .. } => {
            if let Some(abort_val) = find_field(map, b"abort") {
                let msg = match abort_val {
                    LuaValue::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
                    other => format!("aborted by Lua on_syscall ({})", other.type_name()),
                };
                return Ok(SyscallHookAction::Abort(msg));
            }
            if let Some(ret_val) = find_field(map, b"return_val") {
                let LuaValue::Int(ret) = ret_val else {
                    return Err(format!(
                        "on_syscall `return_val` must be integer (got {})",
                        ret_val.type_name()
                    ));
                };
                return Ok(SyscallHookAction::OverrideReturn(*ret));
            }
            if let Some(args_val) = find_field(map, b"override_args") {
                let LuaValue::Table { array, .. } = args_val else {
                    return Err(format!(
                        "on_syscall `override_args` must be array table (got {})",
                        args_val.type_name()
                    ));
                };
                let mut next_args = *orig_args;
                for (i, item) in array.iter().take(6).enumerate() {
                    match item {
                        LuaValue::Int(v) => next_args[i] = *v as u64,
                        LuaValue::Nil => {}
                        other => {
                            return Err(format!(
                                "on_syscall `override_args[{}]` must be integer (got {})",
                                i + 1,
                                other.type_name()
                            ));
                        }
                    }
                }
                return Ok(SyscallHookAction::OverrideArgs(next_args));
            }
            Ok(SyscallHookAction::Continue)
        }
        other => Err(format!(
            "on_syscall returned unsupported type {}",
            other.type_name()
        )),
    }
}

fn decode_mock_net_value(value: &LuaValue) -> Result<MockNetAction, String> {
    let checked_recv = |data: &Vec<u8>| -> Result<MockNetAction, String> {
        if data.len() > MAX_LUA_INJECT_RECV_BYTES {
            return Err(format!(
                "on_mock_net `inject_recv` size {} exceeds cap {MAX_LUA_INJECT_RECV_BYTES}",
                data.len()
            ));
        }
        Ok(MockNetAction::InjectRecv(data.clone()))
    };
    match value {
        LuaValue::Nil | LuaValue::Bool(true) => Ok(MockNetAction::Continue),
        LuaValue::Bool(false) => Ok(MockNetAction::Abort(
            "stopped by Lua on_mock_net".to_string(),
        )),
        LuaValue::Int(errno) => Ok(MockNetAction::OverrideErrno(*errno)),
        LuaValue::Bytes(bytes) => checked_recv(bytes),
        LuaValue::Table { map, .. } => {
            if let Some(abort_val) = find_field(map, b"abort") {
                let msg = match abort_val {
                    LuaValue::Bytes(b) => String::from_utf8_lossy(b).into_owned(),
                    other => format!("aborted by Lua on_mock_net ({})", other.type_name()),
                };
                return Ok(MockNetAction::Abort(msg));
            }
            if let Some(recv_val) = find_field(map, b"inject_recv") {
                let LuaValue::Bytes(data) = recv_val else {
                    return Err(format!(
                        "on_mock_net `inject_recv` must be string/bytes (got {})",
                        recv_val.type_name()
                    ));
                };
                return checked_recv(data);
            }
            if let Some(errno_val) = find_field(map, b"errno") {
                let LuaValue::Int(errno) = errno_val else {
                    return Err(format!(
                        "on_mock_net `errno` must be integer (got {})",
                        errno_val.type_name()
                    ));
                };
                return Ok(MockNetAction::OverrideErrno(*errno));
            }
            Ok(MockNetAction::Continue)
        }
        other => Err(format!(
            "on_mock_net returned unsupported type {}",
            other.type_name()
        )),
    }
}

impl SyscallHook for LuaGuestHookBridge {
    fn on_syscall_enter(
        &mut self,
        event: &SyscallEvent,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> SyscallHookAction {
        let Some(slot) = self.enter_slot.clone() else {
            return SyscallHookAction::Continue;
        };
        let ev_val = syscall_event_to_lua(event);
        let req = EmuCallRequest {
            slot: &slot,
            pc: Address::new(isa.default_space, event.pc),
            args: &[],
            arg_values: &[],
            arg_varnodes: &[],
            extra_lua_args: vec![ev_val],
        };
        match self
            .engine
            .call_with_parts(req, cpu, mmu, isa, &mut self.snapshots)
        {
            Ok(res) => match decode_syscall_enter_value(&res.value, &event.args) {
                Ok(action) => action,
                Err(msg) => {
                    self.record_error(msg.clone());
                    SyscallHookAction::Abort(msg)
                }
            },
            Err(err) => {
                let msg = format!("Lua on_syscall failed: {err}");
                self.record_error(msg.clone());
                SyscallHookAction::Abort(msg)
            }
        }
    }

    fn on_syscall_exit(
        &mut self,
        event: &SyscallEvent,
        ret: i64,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Option<i64> {
        let slot = self.exit_slot.clone()?;
        let ev_val = syscall_event_to_lua(event);
        let req = EmuCallRequest {
            slot: &slot,
            pc: Address::new(isa.default_space, event.pc),
            args: &[],
            arg_values: &[],
            arg_varnodes: &[],
            extra_lua_args: vec![ev_val, LuaValue::Int(ret)],
        };
        match self
            .engine
            .call_with_parts(req, cpu, mmu, isa, &mut self.snapshots)
        {
            Ok(res) => match &res.value {
                LuaValue::Int(v) => Some(*v),
                LuaValue::Table { map, .. } => match find_field(map, b"return_val") {
                    Some(LuaValue::Int(v)) => Some(*v),
                    _ => None,
                },
                _ => None,
            },
            Err(err) => {
                self.record_error(format!("Lua on_syscall_exit failed: {err}"));
                None
            }
        }
    }

    fn on_mock_net(&mut self, event: &MockNetEvent) -> MockNetAction {
        if !self.has_on_mock_net {
            return MockNetAction::Continue;
        }
        let ev_val = mock_net_event_to_lua(event);
        match self.engine.call("on_mock_net", LuaMultiValue(vec![ev_val])) {
            Ok(val) => match decode_mock_net_value(&val) {
                Ok(action) => action,
                Err(msg) => {
                    self.record_error(msg.clone());
                    MockNetAction::Abort(msg)
                }
            },
            Err(err) => {
                let msg = format!("Lua on_mock_net failed: {err}");
                self.record_error(msg.clone());
                MockNetAction::Abort(msg)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_hook_bridge_mock_net_and_fuel_abort() {
        let sb = LuaSandbox::secure().with_fuel(50_000).expect("fuel");
        let bridge = LuaGuestHookBridge::from_sandbox(
            &sb,
            r#"
function on_mock_net(ev)
  print("op=" .. ev.op .. " fd=" .. tostring(ev.fd))
  if ev.op == "recv" then
    return { inject_recv = "MOCK_HTTP_OK" }
  end
  if ev.op == "connect" then
    return { errno = -13 }
  end
end
"#,
        )
        .expect("bridge");
        let mut bridge = bridge;
        assert!(bridge.has_on_mock_net());
        assert_eq!(
            bridge.on_mock_net(&MockNetEvent::Recv {
                fd: 4,
                peer: None,
                max_len: 64,
            }),
            MockNetAction::InjectRecv(b"MOCK_HTTP_OK".to_vec())
        );
        assert_eq!(
            bridge.on_mock_net(&MockNetEvent::Connect {
                fd: 4,
                addr: MockSockAddr::Ipv4 {
                    ip: [127, 0, 0, 1],
                    port: 8080,
                },
            }),
            MockNetAction::OverrideErrno(-13)
        );
        let out = bridge.take_output().expect("output");
        assert!(out.contains("op=recv fd=4"), "out={out}");
        assert!(out.contains("op=connect fd=4"), "out={out}");

        // Infinite loop inside on_mock_net must hit fuel limit and abort fail-closed.
        let mut spin_bridge =
            LuaGuestHookBridge::from_sandbox(&sb, "function on_mock_net(ev) while true do end end")
                .expect("spin bridge");
        let act = spin_bridge.on_mock_net(&MockNetEvent::Close { fd: 3 });
        assert!(matches!(act, MockNetAction::Abort(ref s) if s.contains("fuel")));
    }
}
