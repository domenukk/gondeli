// SPDX-License-Identifier: MIT OR Apache-2.0
//! Private dispatch bootstrap and pre-parse namespace guard for [`crate::runtime::LuaEngine`].

use std::path::{Path, PathBuf};

use cit_lua::{Lua, LuaFunctionRef, LuaMultiValue, LuaValue};

use crate::bridge::HOST_MOD;
use crate::hooks::HookAction;
use crate::runtime::{LuaError, LuaIoMode, map_cit_error};

const BOOT_GLOBAL: &str = "__gndli_boot";
const CHECK_SRC_GLOBAL: &str = "__gndli_check_src";

const ACTION_TAG_KEY: &[u8] = b"__gndli_action";
const ACTION_CONTINUE_TAG: i64 = 0;
const ACTION_SKIP_TAG: i64 = 1;
const ACTION_STOP_TAG: i64 = 2;

const USEROP_TAG_KEY: &[u8] = b"__gndli_userop";
const USEROP_UNHANDLED_TAG: i64 = 1;
const USEROP_HALT_TAG: i64 = 2;
const USEROP_FLUSH_ICACHE_TAG: i64 = 3;

const SYSCALL_TAG_KEY: &[u8] = b"__gndli_syscall";
const SYSCALL_CODE_KEY: &[u8] = b"code";
const SYSCALL_CONTINUE_TAG: i64 = 1;
const SYSCALL_UNHANDLED_TAG: i64 = 2;
const SYSCALL_HALT_TAG: i64 = 3;
const SYSCALL_EXIT_TAG: i64 = 4;

const SINGLE_TAG_ENTRIES: usize = 1;
const EXIT_TAG_ENTRIES: usize = 2;

const BOOTSTRAP_LUA: &str = r##"
do
    local orig_load = load
    local orig_type = type
    local orig_error = error
    local orig_tostring = tostring
    local orig_setmetatable = setmetatable
    local orig_getmetatable = getmetatable
    local orig_next = next
    local orig_select = select
    local orig_string_find = string and string.find or nil
    local orig_string_sub = string and string.sub or nil
    local orig_string_byte = string and string.byte or nil
    local orig_math_type = math and math.type or nil
    local orig_table_concat = table and table.concat or nil
    local orig_io_open = io and io.open or nil
    local orig_file_mt = (io ~= nil and io.stdin ~= nil and orig_getmetatable ~= nil)
        and orig_getmetatable(io.stdin)
        or nil
    local orig_file_idx = (orig_type(orig_file_mt) == "table" and orig_type(orig_file_mt.__index) == "table")
        and orig_file_mt.__index
        or nil
    local orig_file_read = orig_file_idx and orig_file_idx.read or nil
    local orig_file_close = orig_file_idx and orig_file_idx.close or nil
    local orig_check_src = __gndli_check_src
    local handlers = {}
    local sentinel_raw = {}
    local emu_proxy = nil

    local function freeze_table(entries, label)
        local proxy = {}
        orig_setmetatable(proxy, {
            __index = entries,
            __newindex = function()
                orig_error(label .. " is read-only")
            end,
            __metatable = false,
        })
        return proxy
    end

    local function make_sentinel(tag_key, tag_val, label)
        local inner = {}
        inner[tag_key] = tag_val
        local proxy = freeze_table(inner, label)
        sentinel_raw[proxy] = inner
        return proxy
    end

    local function syscall_exit(code)
        local is_int = false
        if orig_type(code) == "number" then
            if orig_math_type ~= nil then
                is_int = orig_math_type(code) == "integer"
            else
                is_int = code % 1 == 0
            end
        end
        if not is_int then
            orig_error("gndli.Syscall.exit: code must be an integer")
        end
        return freeze_table({ __gndli_syscall = 4, code = code }, "gndli.Syscall.exit")
    end

    local action_enum = freeze_table({
        Continue = make_sentinel("__gndli_action", 0, "gndli.Action.Continue"),
        Skip = make_sentinel("__gndli_action", 1, "gndli.Action.Skip"),
        Stop = make_sentinel("__gndli_action", 2, "gndli.Action.Stop"),
    }, "gndli.Action")

    local userop_enum = freeze_table({
        Unhandled = make_sentinel("__gndli_userop", 1, "gndli.UserOp.Unhandled"),
        Halt = make_sentinel("__gndli_userop", 2, "gndli.UserOp.Halt"),
        FlushIcache = make_sentinel("__gndli_userop", 3, "gndli.UserOp.FlushIcache"),
    }, "gndli.UserOp")

    local syscall_enum = freeze_table({
        Continue = make_sentinel("__gndli_syscall", 1, "gndli.Syscall.Continue"),
        Unhandled = make_sentinel("__gndli_syscall", 2, "gndli.Syscall.Unhandled"),
        Halt = make_sentinel("__gndli_syscall", 3, "gndli.Syscall.Halt"),
        exit = syscall_exit,
    }, "gndli.Syscall")

    local function unwrap_return(ret)
        if orig_type(ret) ~= "table" then
            return ret
        end
        local known = sentinel_raw[ret]
        if known ~= nil then
            local copy = {}
            for k, v in orig_next, known do
                copy[k] = v
            end
            return copy
        end
        if orig_next(ret) == nil then
            local sc = ret.__gndli_syscall
            if orig_type(sc) == "number" then
                if sc == 4 then
                    return { __gndli_syscall = sc, code = ret.code }
                end
                return { __gndli_syscall = sc }
            end
            local act = ret.__gndli_action
            if orig_type(act) == "number" then
                return { __gndli_action = act }
            end
            local uop = ret.__gndli_userop
            if orig_type(uop) == "number" then
                return { __gndli_userop = uop }
            end
        end
        return ret
    end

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
            Action = action_enum,
            UserOp = userop_enum,
            Syscall = syscall_enum,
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
        return unwrap_return(fn(emu_proxy, ...))
    end

    local function remove_slot(slot_key)
        handlers[slot_key] = nil
    end

    local function reject_binary_mode(mode)
        if mode == nil then
            return false
        end
        local ms = orig_tostring(mode)
        return orig_string_find ~= nil and orig_string_find(ms, "b", 1, true) ~= nil
    end

    local function safe_load(chunk, chunkname, mode, ...)
        if reject_binary_mode(mode) then
            return nil, "binary chunk loading is disabled"
        end
        local src = nil
        local ct = orig_type(chunk)
        if ct == "string" or ct == "number" then
            src = orig_tostring(chunk)
        elseif ct == "function" then
            local parts = {}
            local idx = 1
            while true do
                local piece = chunk()
                if piece == nil or piece == "" then
                    break
                end
                local pt = orig_type(piece)
                if pt ~= "string" and pt ~= "number" then
                    return nil, "reader function must return a string"
                end
                parts[idx] = orig_tostring(piece)
                idx = idx + 1
            end
            src = orig_table_concat(parts)
        else
            return orig_load(chunk, chunkname, "t")
        end
        if orig_check_src ~= nil then
            local ok, err = orig_check_src(src)
            if not ok then
                return nil, err
            end
        end
        if orig_select("#", ...) >= 1 then
            local env = orig_select(1, ...)
            return orig_load(src, chunkname, "t", env)
        end
        return orig_load(src, chunkname, "t")
    end

    local function read_and_check_file(fname)
        if orig_io_open == nil or orig_check_src == nil then
            return nil, "file loading is disabled"
        end
        if orig_file_read == nil or orig_file_close == nil then
            return nil, "file loading is disabled"
        end
        local fh, oerr = orig_io_open(fname, "rb")
        if fh == nil then
            return nil, "cannot open " .. orig_tostring(oerr)
        end
        local raw = orig_file_read(fh, "a")
        orig_file_close(fh)
        if orig_type(raw) ~= "string" then
            return nil, "cannot read " .. fname
        end
        if orig_string_find(raw, "\0", 1, true) ~= nil then
            return nil, "Lua source must not contain embedded NUL bytes"
        end
        local prepared = raw
        if orig_string_sub(prepared, 1, 3) == "\239\187\191" then
            prepared = orig_string_sub(prepared, 4)
        end
        if orig_string_sub(prepared, 1, 1) == "#" then
            local nl = orig_string_find(prepared, "\n", 1, true)
            if nl == nil then
                prepared = ""
            else
                local tail = orig_string_sub(prepared, nl + 1)
                if orig_string_byte(tail, 1) == 27 then
                    return nil, "binary chunk loading is disabled"
                end
                prepared = "\n" .. tail
            end
        end
        if orig_string_byte(prepared, 1) == 27 then
            return nil, "binary chunk loading is disabled"
        end
        local ok, cerr = orig_check_src(prepared)
        if not ok then
            return nil, cerr
        end
        return prepared, nil
    end

    local function safe_loadfile(filename, mode, ...)
        if reject_binary_mode(mode) then
            return nil, "binary chunk loading is disabled"
        end
        if orig_io_open == nil or orig_check_src == nil then
            return nil, "loadfile is disabled"
        end
        local ft = orig_type(filename)
        if ft ~= "string" and ft ~= "number" then
            return nil, "bad argument #1 to 'loadfile' (string expected, got " .. ft .. ")"
        end
        local fname = orig_tostring(filename)
        local prepared, err = read_and_check_file(fname)
        if prepared == nil then
            return nil, err
        end
        if orig_select("#", ...) >= 1 then
            local env = orig_select(1, ...)
            return orig_load(prepared, "@" .. fname, "t", env)
        end
        return orig_load(prepared, "@" .. fname, "t")
    end

    local function safe_dofile(filename)
        local fn, err = safe_loadfile(filename, "t")
        if fn == nil then
            orig_error(err)
        end
        return fn()
    end

    local function finalize_sandbox(allow_io, deterministic)
        debug = nil
        if package ~= nil then
            if orig_type(package.loaded) == "table" then
                package.loaded.debug = nil
            end
            package.loadlib = nil
            if orig_type(package.searchers) == "table" then
                package.searchers[3] = nil
                local pkg = package
                local orig_sp = package.searchpath
                if orig_type(orig_sp) == "function" then
                    package.searchers[2] = function(modname)
                        local mt = orig_type(modname)
                        if mt ~= "string" and mt ~= "number" then
                            orig_error("bad argument #1 to module searcher (string expected, got " .. mt .. ")")
                        end
                        local mname = orig_tostring(modname)
                        local path_tmpl = pkg.path
                        if orig_type(path_tmpl) ~= "string" then
                            orig_error("'package.path' must be a string")
                        end
                        local found, miss = orig_sp(mname, path_tmpl)
                        if found == nil then
                            return miss
                        end
                        local prepared, rerr = read_and_check_file(found)
                        if prepared == nil then
                            orig_error("error loading module '" .. mname .. "' from file '" .. found .. "':\n\t" .. orig_tostring(rerr))
                        end
                        local loader, lerr = orig_load(prepared, "@" .. found, "t")
                        if loader == nil then
                            orig_error("error loading module '" .. mname .. "' from file '" .. found .. "':\n\t" .. orig_tostring(lerr))
                        end
                        return loader, found
                    end
                end
            end
        end
        if string ~= nil then
            string.dump = nil
        end
        if os ~= nil then
            os.execute = nil
            os.exit = nil
            if deterministic then
                os.clock = nil
                os.time = nil
                local orig_os_date = os.date
                if orig_type(orig_os_date) == "function" then
                    os.date = function(fmt, time_val)
                        if time_val == nil then
                            orig_error("os.date() without explicit timestamp is disabled in deterministic mode")
                        end
                        return orig_os_date(fmt, time_val)
                    end
                end
            end
        end
        if io ~= nil then
            io.popen = nil
        end
        collectgarbage = nil
        cit = nil
        __cit = nil
        luafl = nil
        -- cit-lua 0.1.0 exposes this reserved intrinsic namespace even under with_strict_sandbox(true).
        boajit = nil
        if allow_io then
            load = safe_load
            loadfile = safe_loadfile
            dofile = safe_dofile
        else
            coroutine = nil
            load = nil
        end
    end

    gndli = freeze_table({
        Action = action_enum,
        UserOp = userop_enum,
        Syscall = syscall_enum,
    }, "gndli")

    __gndli_boot = {
        install_emu = install_emu,
        compile_slot = compile_slot,
        invoke_slot = invoke_slot,
        remove_slot = remove_slot,
        finalize_sandbox = finalize_sandbox,
    }
end
"##;

/// GC-rooted, non-global dispatch closures created before any untrusted script runs.
pub(crate) struct PrivateDispatch {
    pub(crate) install_emu: LuaFunctionRef,
    pub(crate) compile_slot: LuaFunctionRef,
    pub(crate) invoke_slot: LuaFunctionRef,
    pub(crate) remove_slot: LuaFunctionRef,
}

/// Capture pristine init-time builtins into private closures and shadow dangerous globals.
pub(crate) fn bootstrap_sandbox_and_dispatch(
    lua: &mut Lua,
    io_mode: &LuaIoMode,
    deterministic: bool,
) -> Result<PrivateDispatch, LuaError> {
    let allow_io = !matches!(io_mode, LuaIoMode::Sandboxed);
    if allow_io {
        let _vm = lua
            .register_raw_fn(CHECK_SRC_GLOBAL, |_call, args| {
                let raw = match args.first() {
                    Some(LuaValue::Bytes(bytes)) => bytes.as_slice(),
                    _ => return Ok(vec![LuaValue::Bool(true)]),
                };
                if raw.contains(&0) {
                    return Ok(vec![
                        LuaValue::Bool(false),
                        LuaValue::Bytes(b"Lua source must not contain embedded NUL bytes".to_vec()),
                    ]);
                }
                let text = String::from_utf8_lossy(raw);
                match reject_forbidden_namespaces(&text) {
                    Ok(()) => Ok(vec![LuaValue::Bool(true)]),
                    Err(err) => Ok(vec![
                        LuaValue::Bool(false),
                        LuaValue::Bytes(err.to_string().into_bytes()),
                    ]),
                }
            })
            .map_err(map_cit_error)?;
    }
    let exec_res = lua.exec(BOOTSTRAP_LUA).map_err(map_cit_error);
    if allow_io {
        let _cleared = lua.set(CHECK_SRC_GLOBAL, LuaValue::Nil);
    }
    exec_res?;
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
    let finalize = lua
        .get_function_ref(&format!("{BOOT_GLOBAL}.finalize_sandbox"))
        .map_err(map_cit_error)?;
    let fin_args = LuaMultiValue(vec![
        LuaValue::Bool(allow_io),
        LuaValue::Bool(deterministic),
    ]);
    let fin_res = finalize.call::<()>(lua, fin_args).map_err(map_cit_error);
    finalize.release(lua);
    lua.set(BOOT_GLOBAL, LuaValue::Nil).map_err(map_cit_error)?;
    fin_res?;
    Ok(PrivateDispatch {
        install_emu,
        compile_slot,
        invoke_slot,
        remove_slot,
    })
}

/// Decoded typed sentinel table from `gndli.UserOp.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodedUserOpSentinel {
    /// `gndli.UserOp.Unhandled`.
    Unhandled,
    /// `gndli.UserOp.Halt`.
    Halt,
    /// `gndli.UserOp.FlushIcache`.
    FlushIcache,
}

/// Decoded typed sentinel table from `gndli.Syscall.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecodedSyscallSentinel {
    /// `gndli.Syscall.Continue`.
    Continue,
    /// `gndli.Syscall.Unhandled`.
    Unhandled,
    /// `gndli.Syscall.Halt`.
    Halt,
    /// `gndli.Syscall.exit(code)`.
    Exit(i32),
}

fn find_table_field<'a>(map: &'a [(LuaValue, LuaValue)], key: &[u8]) -> Option<&'a LuaValue> {
    map.iter().find_map(|(k, v)| match k {
        LuaValue::Bytes(kb) if kb.as_slice() == key => Some(v),
        _ => None,
    })
}

fn has_any_sentinel_key(map: &[(LuaValue, LuaValue)]) -> bool {
    find_table_field(map, ACTION_TAG_KEY).is_some()
        || find_table_field(map, USEROP_TAG_KEY).is_some()
        || find_table_field(map, SYSCALL_TAG_KEY).is_some()
}

/// Decode a `gndli.Action.*` tagged sentinel table when `value` is a table.
pub(crate) fn decode_action_table(value: &LuaValue) -> Option<Result<HookAction, LuaError>> {
    let LuaValue::Table { array, map } = value else {
        return None;
    };
    if !array.is_empty() || map.len() != SINGLE_TAG_ENTRIES {
        if has_any_sentinel_key(map) {
            return Some(Err(LuaError::Runtime(
                "malformed gndli.Action sentinel table".to_string(),
            )));
        }
        return None;
    }
    let Some(tag_val) = find_table_field(map, ACTION_TAG_KEY) else {
        if has_any_sentinel_key(map) {
            return Some(Err(LuaError::Runtime(
                "expected gndli.Action sentinel table, got mismatched sentinel".to_string(),
            )));
        }
        return None;
    };
    match tag_val {
        LuaValue::Int(ACTION_CONTINUE_TAG) => Some(Ok(HookAction::Continue)),
        LuaValue::Int(ACTION_SKIP_TAG) => Some(Ok(HookAction::Skip)),
        LuaValue::Int(ACTION_STOP_TAG) => Some(Ok(HookAction::Stop)),
        LuaValue::Int(other) => Some(Err(LuaError::Runtime(format!(
            "unknown gndli.Action sentinel tag {other}"
        )))),
        other => Some(Err(LuaError::Runtime(format!(
            "invalid gndli.Action sentinel tag type {}",
            other.type_name()
        )))),
    }
}

/// Decode a `gndli.UserOp.*` tagged sentinel table when `value` is a table.
pub(crate) fn decode_userop_table(
    value: &LuaValue,
) -> Option<Result<DecodedUserOpSentinel, String>> {
    let LuaValue::Table { array, map } = value else {
        return None;
    };
    if !array.is_empty() || map.len() != SINGLE_TAG_ENTRIES {
        if has_any_sentinel_key(map) {
            return Some(Err("malformed gndli.UserOp sentinel table".to_string()));
        }
        return None;
    }
    let Some(tag_val) = find_table_field(map, USEROP_TAG_KEY) else {
        if has_any_sentinel_key(map) {
            return Some(Err(
                "expected gndli.UserOp sentinel table, got mismatched sentinel".to_string(),
            ));
        }
        return None;
    };
    match tag_val {
        LuaValue::Int(USEROP_UNHANDLED_TAG) => Some(Ok(DecodedUserOpSentinel::Unhandled)),
        LuaValue::Int(USEROP_HALT_TAG) => Some(Ok(DecodedUserOpSentinel::Halt)),
        LuaValue::Int(USEROP_FLUSH_ICACHE_TAG) => Some(Ok(DecodedUserOpSentinel::FlushIcache)),
        LuaValue::Int(other) => Some(Err(format!("unknown gndli.UserOp sentinel tag {other}"))),
        other => Some(Err(format!(
            "invalid gndli.UserOp sentinel tag type {}",
            other.type_name()
        ))),
    }
}

/// Decode a `gndli.Syscall.*` tagged sentinel table when `value` is a table.
pub(crate) fn decode_syscall_table(
    value: &LuaValue,
) -> Option<Result<DecodedSyscallSentinel, String>> {
    let LuaValue::Table { array, map } = value else {
        return None;
    };
    let tag_val = find_table_field(map, SYSCALL_TAG_KEY);
    let Some(tag_val) = tag_val else {
        if has_any_sentinel_key(map) {
            return Some(Err(
                "expected gndli.Syscall sentinel table, got mismatched sentinel".to_string(),
            ));
        }
        return None;
    };
    if !array.is_empty() {
        return Some(Err("malformed gndli.Syscall sentinel table".to_string()));
    }
    match tag_val {
        LuaValue::Int(SYSCALL_CONTINUE_TAG) if map.len() == SINGLE_TAG_ENTRIES => {
            Some(Ok(DecodedSyscallSentinel::Continue))
        }
        LuaValue::Int(SYSCALL_UNHANDLED_TAG) if map.len() == SINGLE_TAG_ENTRIES => {
            Some(Ok(DecodedSyscallSentinel::Unhandled))
        }
        LuaValue::Int(SYSCALL_HALT_TAG) if map.len() == SINGLE_TAG_ENTRIES => {
            Some(Ok(DecodedSyscallSentinel::Halt))
        }
        LuaValue::Int(SYSCALL_EXIT_TAG) if map.len() == EXIT_TAG_ENTRIES => {
            match find_table_field(map, SYSCALL_CODE_KEY) {
                Some(LuaValue::Int(code)) => Some(Ok(DecodedSyscallSentinel::Exit(*code as i32))),
                Some(other) => Some(Err(format!(
                    "gndli.Syscall.exit code must be an integer, got {}",
                    other.type_name()
                ))),
                None => Some(Err("gndli.Syscall.exit missing `code` field".to_string())),
            }
        }
        LuaValue::Int(other) => Some(Err(format!(
            "unknown or malformed gndli.Syscall sentinel tag {other}"
        ))),
        other => Some(Err(format!(
            "invalid gndli.Syscall sentinel tag type {}",
            other.type_name()
        ))),
    }
}

#[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
struct TrustedRootTarget {
    rel: &'static str,
    abs: &'static str,
}

#[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
fn resolve_trusted_root_symlink(path: &Path) -> Option<PathBuf> {
    let Ok(target) = std::fs::read_link(path) else {
        return None;
    };
    let expected = match path.to_str()? {
        "/tmp" => TrustedRootTarget {
            rel: "private/tmp",
            abs: "/private/tmp",
        },
        "/var" => TrustedRootTarget {
            rel: "private/var",
            abs: "/private/var",
        },
        "/etc" => TrustedRootTarget {
            rel: "private/etc",
            abs: "/private/etc",
        },
        _ => return None,
    };
    let Ok(priv_meta) = std::fs::symlink_metadata("/private") else {
        return None;
    };
    if priv_meta.file_type().is_symlink() || !priv_meta.is_dir() {
        return None;
    }
    let resolved = PathBuf::from(expected.abs);
    if target == Path::new(expected.rel) || target == resolved {
        let Ok(meta) = std::fs::symlink_metadata(&resolved) else {
            return None;
        };
        if !meta.file_type().is_symlink() && meta.is_dir() {
            return Some(resolved);
        }
    }
    None
}

/// Validate that `dir` is an existing directory containing no untrusted symlinks (leaf or
/// ancestor) and no embedded NUL bytes, returning its symlink-free resolved path.
pub(crate) fn validate_scoped_dir(dir: &Path) -> Result<PathBuf, LuaError> {
    if dir.as_os_str().is_empty() {
        return Err(LuaError::InvalidConfig(
            "Lua scoped directory path must not be empty".to_string(),
        ));
    }
    if dir.to_string_lossy().as_bytes().contains(&0) {
        return Err(LuaError::InvalidConfig(
            "Lua scoped directory path must not contain embedded NUL bytes".to_string(),
        ));
    }
    #[cfg(target_arch = "wasm32")]
    {
        Err(LuaError::InvalidConfig(
            "LuaIoMode::ScopedDir is not supported on wasm32".to_string(),
        ))
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::path::Component;

        let anchored = if dir.is_absolute() {
            dir.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|err| {
                    LuaError::InvalidConfig(format!(
                        "failed to resolve current directory for Lua scoped dir: {err}"
                    ))
                })?
                .join(dir)
        };
        let comps: Vec<Component<'_>> = anchored
            .components()
            .filter(|c| !matches!(c, Component::CurDir))
            .collect();
        let mut cur = PathBuf::new();
        for (idx, comp) in comps.iter().enumerate() {
            let has_more = idx + 1 < comps.len();
            match *comp {
                Component::Prefix(prefix) => cur.push(prefix.as_os_str()),
                Component::RootDir => cur.push(Component::RootDir.as_os_str()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if cur.parent().is_some() {
                        let _popped = cur.pop();
                    }
                }
                Component::Normal(seg) => {
                    let next = cur.join(seg);
                    let meta = std::fs::symlink_metadata(&next).map_err(|err| {
                        LuaError::InvalidConfig(format!(
                            "Lua scoped directory `{}` is inaccessible: {err}",
                            dir.display()
                        ))
                    })?;
                    if meta.file_type().is_symlink() {
                        #[cfg(target_os = "macos")]
                        if has_more && let Some(resolved) = resolve_trusted_root_symlink(&next) {
                            cur = resolved;
                            continue;
                        }
                        return Err(LuaError::InvalidConfig(format!(
                            "Lua scoped directory `{}` must not traverse symlink `{}`",
                            dir.display(),
                            next.display()
                        )));
                    }
                    if !meta.is_dir() {
                        let kind = if has_more { "ancestor" } else { "path" };
                        return Err(LuaError::InvalidConfig(format!(
                            "Lua scoped directory {kind} `{}` is not a directory",
                            next.display()
                        )));
                    }
                    cur = next;
                }
            }
        }
        let final_meta = std::fs::symlink_metadata(&cur).map_err(|err| {
            LuaError::InvalidConfig(format!(
                "Lua scoped directory `{}` is inaccessible: {err}",
                dir.display()
            ))
        })?;
        if final_meta.file_type().is_symlink() || !final_meta.is_dir() {
            return Err(LuaError::InvalidConfig(format!(
                "Lua scoped directory `{}` must be an existing non-symlink directory",
                dir.display()
            )));
        }
        Ok(cur)
    }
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

const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];
const SHEBANG_BYTE: u8 = b'#';
const SHEBANG_BANG: u8 = b'!';
const ASCII_VT: u8 = 0x0b;
const ASCII_FF: u8 = 0x0c;

/// Return `true` for Lua 5.4 ASCII whitespace (including `0x0b` `\v`, matching `cit-lua`).
#[inline]
const fn is_lua_whitespace(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | ASCII_VT | ASCII_FF)
}

#[inline]
fn skip_utf8_bom(bytes: &[u8]) -> usize {
    if bytes.starts_with(UTF8_BOM) {
        UTF8_BOM.len()
    } else {
        0
    }
}

/// Skip an optional UTF-8 BOM at byte 0 and an optional leading `#...` line up to `\n` or `\r`.
fn skip_bom_and_shebang(bytes: &[u8]) -> usize {
    let mut i = skip_utf8_bom(bytes);
    if bytes.get(i).copied() == Some(SHEBANG_BYTE) {
        while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
            i += 1;
        }
    }
    i
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParenState {
    Other,
    EmptyGroup,
    SoleNamespace(&'static str),
}

#[inline]
fn downgrade_paren_top(paren_stack: &mut [ParenState]) {
    if let Some(top) = paren_stack.last_mut() {
        *top = ParenState::Other;
    }
}

fn is_lua_keyword(word: &[u8]) -> bool {
    matches!(
        word,
        b"and"
            | b"break"
            | b"do"
            | b"else"
            | b"elseif"
            | b"end"
            | b"false"
            | b"for"
            | b"function"
            | b"goto"
            | b"if"
            | b"in"
            | b"local"
            | b"nil"
            | b"not"
            | b"or"
            | b"repeat"
            | b"return"
            | b"then"
            | b"true"
            | b"until"
            | b"while"
    )
}

fn skip_quoted_string(bytes: &[u8], start: usize) -> usize {
    let quote = bytes[start];
    let len = bytes.len();
    let mut i = start + 1;
    while i < len {
        let b = bytes[i];
        if b == quote {
            return i + 1;
        }
        if b == b'\n' || b == b'\r' {
            return i;
        }
        if b == b'\\' {
            let i_esc = i + 1;
            if i_esc >= len {
                return len;
            }
            i = match bytes[i_esc] {
                b'z' => {
                    let mut j = i_esc + 1;
                    while j < len && is_lua_whitespace(bytes[j]) {
                        j += 1;
                    }
                    j
                }
                b'\r' => {
                    if bytes.get(i_esc + 1).copied() == Some(b'\n') {
                        i_esc + 2
                    } else {
                        i_esc + 1
                    }
                }
                b'\n' => {
                    if bytes.get(i_esc + 1).copied() == Some(b'\r') {
                        i_esc + 2
                    } else {
                        i_esc + 1
                    }
                }
                _ => i_esc + 1,
            };
        } else {
            i += 1;
        }
    }
    len
}

fn scan_forbidden_namespaces(bytes: &[u8], start: usize) -> Result<(), LuaError> {
    let len = bytes.len();
    let mut i = start;
    let mut prev_was_member_op = false;
    let mut can_precede_call = false;
    let mut pending_ns: Option<&'static str> = None;
    let mut paren_stack: Vec<ParenState> = Vec::new();

    while i < len {
        let b = bytes[i];
        if is_lua_whitespace(b) {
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
            downgrade_paren_top(&mut paren_stack);
            i = skip_quoted_string(bytes, i);
            prev_was_member_op = false;
            can_precede_call = true;
            continue;
        }
        if b == b'['
            && let Some(level) = opening_long_bracket(bytes, i)
        {
            pending_ns = None;
            downgrade_paren_top(&mut paren_stack);
            i = skip_long_bracket(bytes, i + level + 2, level);
            prev_was_member_op = false;
            can_precede_call = true;
            continue;
        }
        if let Some(ns) = pending_ns.take() {
            let is_single_dot = b == b'.' && !(i + 1 < len && bytes[i + 1] == b'.');
            let is_single_colon = b == b':' && !(i + 1 < len && bytes[i + 1] == b':');
            if is_single_dot || is_single_colon {
                return Err(forbidden_ns_err(ns));
            }
        }
        if b == b'(' {
            if let Some(top @ ParenState::SoleNamespace(_)) = paren_stack.last_mut() {
                *top = ParenState::Other;
            }
            paren_stack.push(if can_precede_call {
                ParenState::Other
            } else {
                ParenState::EmptyGroup
            });
            prev_was_member_op = false;
            can_precede_call = false;
            i += 1;
            continue;
        }
        if b == b')' {
            // `cit-lua` unwraps grouping parens around non-call/vararg identifiers (`(boajit).x`).
            if let Some(ParenState::SoleNamespace(ns)) = paren_stack.pop() {
                pending_ns = Some(ns);
                if let Some(top) = paren_stack.last_mut() {
                    *top = if *top == ParenState::EmptyGroup {
                        ParenState::SoleNamespace(ns)
                    } else {
                        ParenState::Other
                    };
                }
            } else {
                downgrade_paren_top(&mut paren_stack);
            }
            prev_was_member_op = false;
            can_precede_call = true;
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let tok_start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &bytes[tok_start..i];
            let matched = if prev_was_member_op {
                None
            } else {
                match word {
                    b"cit" => Some("cit"),
                    b"luafl" => Some("luafl"),
                    // cit-lua 0.1.0 reserved intrinsic namespace (GeneralBuiltin::from_luafl_name).
                    b"boajit" => Some("boajit"),
                    b"__cit" => Some("__cit"),
                    b"gndli_emu_bridge" => Some("gndli_emu_bridge"),
                    _ => None,
                }
            };
            pending_ns = matched;
            if let Some(top) = paren_stack.last_mut() {
                *top = match (*top, matched) {
                    (ParenState::EmptyGroup, Some(ns)) => ParenState::SoleNamespace(ns),
                    _ => ParenState::Other,
                };
            }
            prev_was_member_op = false;
            can_precede_call = !is_lua_keyword(word);
            continue;
        }
        downgrade_paren_top(&mut paren_stack);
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
            can_precede_call = false;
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
            can_precede_call = false;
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
            can_precede_call = false;
            continue;
        }
        prev_was_member_op = false;
        can_precede_call = matches!(b, b']' | b'}');
        i += 1;
    }
    Ok(())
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
    let after_bom = skip_utf8_bom(bytes);
    let after_shebang = skip_bom_and_shebang(bytes);
    scan_forbidden_namespaces(bytes, after_shebang)?;
    // `cit-lua`'s `Lua::eval` first tries `return <no_bom>\n` before falling back to shebang
    // skipping, so a leading `#` (other than `#!`, which is always a lex error after `return `)
    // can also execute on line 1 as Lua's length operator (e.g. `#{boajit.crc32("hello")}`).
    if after_shebang > after_bom && bytes.get(after_bom + 1).copied() != Some(SHEBANG_BANG) {
        scan_forbidden_namespaces(bytes, after_bom)?;
    }
    Ok(())
}
