// SPDX-License-Identifier: MIT OR Apache-2.0
//! Private dispatch bootstrap and pre-parse namespace guard for [`crate::runtime::LuaEngine`].

use cit_lua::{Lua, LuaFunctionRef, LuaMultiValue, LuaValue};

use crate::bridge::HOST_MOD;
use crate::runtime::{LuaError, map_cit_error};

const BOOT_GLOBAL: &str = "__gndli_boot";

const BOOTSTRAP_LUA: &str = r#"
do
    local orig_load = load
    local orig_type = type
    local orig_error = error
    local orig_tostring = tostring
    local orig_setmetatable = setmetatable
    local handlers = {}
    local emu_proxy = nil

    local function install_emu(bridge, proxy)
        local impl = {
            reg_read = bridge.reg_read,
            reg_write = bridge.reg_write,
            reg_read_bytes = bridge.reg_read_bytes,
            reg_write_bytes = bridge.reg_write_bytes,
            mem_read = bridge.mem_read,
            mem_write = bridge.mem_write,
            pc = bridge.pc,
            set_pc = bridge.set_pc,
            icount = bridge.icount,
            arg = bridge.arg,
            arg_bytes = bridge.arg_bytes,
            arg_varnode = bridge.arg_varnode,
            call_arg = bridge.call_arg,
            return_from_hook = bridge.return_from_hook,
            snapshot = bridge.snapshot,
            restore = bridge.restore,
        }
        local args_table = bridge.args_table
        orig_setmetatable(proxy, {
            __index = function(_tbl, key)
                if key == "args" then
                    return args_table()
                end
                return impl[key]
            end,
            __newindex = function()
                orig_error("emu table is read-only")
            end,
            __metatable = false,
        })
        emu_proxy = proxy
    end

    local function compile_slot(slot_key, source)
        local chunk, err = orig_load(source, "=gndli_handler", "t")
        if chunk == nil then
            return orig_tostring(err)
        end
        local fn = chunk()
        if orig_type(fn) ~= "function" then
            orig_error("Lua handler script must return a function")
        end
        handlers[slot_key] = fn
        return nil
    end

    local function invoke_slot(slot_key, ...)
        local fn = handlers[slot_key]
        if orig_type(fn) ~= "function" then
            orig_error("missing Lua handler " .. orig_tostring(slot_key))
        end
        return fn(emu_proxy, ...)
    end

    local function remove_slot(slot_key)
        handlers[slot_key] = nil
    end

    __gndli_boot = {
        install_emu = install_emu,
        compile_slot = compile_slot,
        invoke_slot = invoke_slot,
        remove_slot = remove_slot,
    }
    coroutine = nil
    load = nil
    cit = nil
    __cit = nil
    luafl = nil
    -- cit-lua 0.1.0 exposes this reserved intrinsic namespace even under with_strict_sandbox(true).
    boajit = nil
end
"#;

/// GC-rooted, non-global dispatch closures created before any untrusted script runs.
pub(crate) struct PrivateDispatch {
    pub(crate) install_emu: LuaFunctionRef,
    pub(crate) compile_slot: LuaFunctionRef,
    pub(crate) invoke_slot: LuaFunctionRef,
    pub(crate) remove_slot: LuaFunctionRef,
}

/// Capture pristine init-time builtins into private closures and shadow dangerous globals.
pub(crate) fn bootstrap_sandbox_and_dispatch(lua: &mut Lua) -> Result<PrivateDispatch, LuaError> {
    lua.exec(BOOTSTRAP_LUA).map_err(map_cit_error)?;
    let install_emu = lua
        .get_function_ref(&format!("{BOOT_GLOBAL}.install_emu"))
        .map_err(map_cit_error)?;
    let compile_slot = lua
        .get_function_ref(&format!("{BOOT_GLOBAL}.compile_slot"))
        .map_err(map_cit_error)?;
    let invoke_slot = lua
        .get_function_ref(&format!("{BOOT_GLOBAL}.invoke_slot"))
        .map_err(map_cit_error)?;
    let remove_slot = lua
        .get_function_ref(&format!("{BOOT_GLOBAL}.remove_slot"))
        .map_err(map_cit_error)?;
    lua.set(BOOT_GLOBAL, LuaValue::Nil).map_err(map_cit_error)?;
    Ok(PrivateDispatch {
        install_emu,
        compile_slot,
        invoke_slot,
        remove_slot,
    })
}

/// Snapshot the freshly bound `gndli_emu_bridge` host module into a read-only proxy stored inside
/// `dispatch` (and mirrored to global `emu`), then clear the mutable global `gndli_emu_bridge`.
pub(crate) fn install_emu_into_dispatch(
    lua: &mut Lua,
    dispatch: &PrivateDispatch,
) -> Result<(), LuaError> {
    let bridge_ref = lua.get_table_ref(HOST_MOD).map_err(map_cit_error)?;
    let proxy_ref = match lua.create_table_ref().map_err(map_cit_error) {
        Ok(r) => r,
        Err(err) => {
            bridge_ref.release(lua);
            let _cleared = lua.set(HOST_MOD, LuaValue::Nil);
            return Err(err);
        }
    };
    let args = LuaMultiValue(vec![
        LuaValue::TableRef(bridge_ref),
        LuaValue::TableRef(proxy_ref),
    ]);
    let call_res = dispatch
        .install_emu
        .call::<()>(lua, args)
        .map_err(map_cit_error);
    bridge_ref.release(lua);
    let clear_res = lua.set(HOST_MOD, LuaValue::Nil).map_err(map_cit_error);
    if let Err(err) = call_res {
        proxy_ref.release(lua);
        return Err(err);
    }
    let set_res = lua
        .set("emu", LuaValue::TableRef(proxy_ref))
        .map_err(map_cit_error);
    proxy_ref.release(lua);
    clear_res?;
    set_res
}

fn forbidden_ns_err(ns: &str) -> LuaError {
    LuaError::Compile(format!(
        "access to restricted namespace `{ns}` is forbidden in strict sandbox"
    ))
}

fn opening_long_bracket(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start).copied() != Some(b'[') {
        return None;
    }
    let mut level = 0usize;
    while bytes.get(start + 1 + level).copied() == Some(b'=') {
        level += 1;
    }
    (bytes.get(start + 1 + level).copied() == Some(b'[')).then_some(level)
}

fn skip_long_bracket(bytes: &[u8], mut i: usize, level: usize) -> usize {
    let len = bytes.len();
    while i < len {
        if bytes[i] == b']' && i + 1 + level < len {
            let mut eq = 0usize;
            while eq < level && bytes[i + 1 + eq] == b'=' {
                eq += 1;
            }
            if eq == level && bytes[i + 1 + level] == b']' {
                return i + level + 2;
            }
        }
        i += 1;
    }
    len
}

fn skip_quoted_string(bytes: &[u8], start: usize) -> usize {
    let quote = bytes[start];
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' {
            i += 1;
            if i < bytes.len() {
                if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        i += 1;
        if b == quote || b == b'\n' || b == b'\r' {
            break;
        }
    }
    i
}

/// Reject embedded NUL bytes and direct root-namespace member access to reserved `cit-lua`
/// intrinsic namespaces and `gndli_emu_bridge` outside comments and string literals before
/// handing source to `cit-lua`.
pub(crate) fn reject_forbidden_namespaces(source: &str) -> Result<(), LuaError> {
    let bytes = source.as_bytes();
    if bytes.contains(&0) {
        return Err(LuaError::InvalidConfig(
            "Lua source must not contain embedded NUL bytes".to_string(),
        ));
    }
    let len = bytes.len();
    let mut i = 0usize;
    let mut prev_was_member_op = false;
    let mut pending_ns: Option<&'static str> = None;

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < len && bytes[i + 1] == b'-' {
            i += 2;
            if let Some(level) = opening_long_bracket(bytes, i) {
                i = skip_long_bracket(bytes, i + level + 2, level);
            } else {
                while i < len && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'\'' || b == b'"' {
            pending_ns = None;
            i = skip_quoted_string(bytes, i);
            prev_was_member_op = false;
            continue;
        }
        if b == b'['
            && let Some(level) = opening_long_bracket(bytes, i)
        {
            pending_ns = None;
            i = skip_long_bracket(bytes, i + level + 2, level);
            prev_was_member_op = false;
            continue;
        }
        if let Some(ns) = pending_ns.take() {
            let is_single_dot = b == b'.' && !(i + 1 < len && bytes[i + 1] == b'.');
            let is_single_colon = b == b':' && !(i + 1 < len && bytes[i + 1] == b':');
            if is_single_dot || is_single_colon {
                return Err(forbidden_ns_err(ns));
            }
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if !prev_was_member_op {
                pending_ns = match &bytes[start..i] {
                    b"cit" => Some("cit"),
                    b"luafl" => Some("luafl"),
                    // cit-lua 0.1.0 reserved intrinsic namespace (GeneralBuiltin::from_luafl_name).
                    b"boajit" => Some("boajit"),
                    b"__cit" => Some("__cit"),
                    b"gndli_emu_bridge" => Some("gndli_emu_bridge"),
                    _ => None,
                };
            }
            prev_was_member_op = false;
            continue;
        }
        if b.is_ascii_digit() {
            i += 1;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || (bytes[i] == b'.' && !(i + 1 < len && bytes[i + 1] == b'.')))
            {
                i += 1;
            }
            prev_was_member_op = false;
            continue;
        }
        if b == b'.' {
            if i + 1 < len && bytes[i + 1] == b'.' {
                i += if i + 2 < len && bytes[i + 2] == b'.' {
                    3
                } else {
                    2
                };
                prev_was_member_op = false;
            } else {
                i += 1;
                prev_was_member_op = true;
            }
            continue;
        }
        if b == b':' {
            if i + 1 < len && bytes[i + 1] == b':' {
                i += 2;
                prev_was_member_op = false;
            } else {
                i += 1;
                prev_was_member_op = true;
            }
            continue;
        }
        prev_was_member_op = false;
        i += 1;
    }
    Ok(())
}
