//! Known libc signature defaults and variadic `printf`/`scanf` format-string parsing.

use gndli_core::{Address, ProgramView, SymbolKind, Varnode};
use gndli_lift::{CfgEdgeKind, LiftedFunction};
use gndli_sleigh::{CompiledIsa, PcodeOp};

use crate::ast::{AstType, AstVar, read_ro_c_string, sanitize_c_ident};
use crate::calls::{AbiInfo, RecoveredProto, TrivialKind};

/// Return `true` if `name` is a standard libc imported data global (e.g. `stdout`, `stderr`,
/// `stdin`, `environ`) rather than a callable function, so GOT references emit `extern` data
/// declarations instead of bogus function prototypes.
#[must_use]
pub(crate) fn is_libc_data_global(name: &str) -> bool {
    let base = name.split('@').next().unwrap_or(name);
    matches!(
        base,
        "stdout"
            | "stderr"
            | "stdin"
            | "errno"
            | "optarg"
            | "optind"
            | "opterr"
            | "optopt"
            | "environ"
            | "__environ"
            | "__progname"
            | "__progname_full"
            | "program_invocation_name"
            | "program_invocation_short_name"
    )
}

/// Return `true` when `name` denotes the 64-bit Windows (`RCX, RDX, R8, R9`) ABI.
pub(crate) fn is_win64_conv_name(name: &str) -> bool {
    gndli_ir::is_win64_cc_name(name)
}

/// Canonical Microsoft x64 (Win64) calling convention (`RCX, RDX, R8, R9`, `XMM0..XMM3`).
pub(crate) fn builtin_win64_abi() -> AbiInfo {
    let to_vec = |xs: &[&str]| xs.iter().map(|s| (*s).to_string()).collect();
    let to_set = |xs: &[&str]| xs.iter().map(|s| s.to_ascii_lowercase()).collect();
    AbiInfo {
        name: "Win64".to_string(),
        int_arg_regs: to_vec(&["RCX", "RDX", "R8", "R9"]),
        float_arg_regs: to_vec(&["XMM0", "XMM1", "XMM2", "XMM3"]),
        int_ret_regs: to_vec(&["RAX"]),
        float_ret_regs: to_vec(&["XMM0"]),
        unaffected: to_set(&[
            "rbx", "ebx", "bx", "bl", "rbp", "ebp", "bp", "rdi", "edi", "di", "dil", "rsi", "esi",
            "si", "sil", "r12", "r12d", "r13", "r13d", "r14", "r14d", "r15", "r15d", "rsp", "esp",
            "df", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
            "xmm15",
        ]),
        killed_by_call: to_set(&["rax", "rcx", "rdx", "r8", "r9", "r10", "r11"]),
        stack_pointer: Some("rsp".to_string()),
        frame_pointer: Some("rbp".to_string()),
        return_addr_reg: None,
        stack_shift: 8,
        ptr_bits: 64,
        unaffected_ranges: Vec::new(),
    }
}

pub(crate) fn builtin_for_view_abi(view: &ProgramView) -> AbiInfo {
    let bits = view
        .default_space()
        .map_or(64u16, |s| u16::from(s.addr_bytes.max(1)) * 8);
    if view.arch() == gndli_core::ArchId::X86_64 {
        let mut win64 = 0usize;
        let mut other = 0usize;
        for cc in view.functions().filter_map(|f| f.calling_conv.as_deref()) {
            if is_win64_conv_name(cc) {
                win64 += 1;
            } else {
                other += 1;
            }
        }
        if win64 > 0 && other == 0 {
            return builtin_win64_abi();
        }
    }
    AbiInfo::builtin_for_arch(view.arch(), bits)
}

/// Return `true` if `base` matches a known built-in libc prototype name.
pub(crate) fn is_builtin_libc_name(base: &str) -> bool {
    let abi = AbiInfo::builtin_for_arch(gndli_core::ArchId::X86_64, 64);
    builtin_libc_proto(base, &abi).is_some()
}

pub(crate) fn builtin_libc_proto(raw_name: &str, abi: &AbiInfo) -> Option<RecoveredProto> {
    let base = raw_name.split('@').next().unwrap_or(raw_name);
    let clean = sanitize_c_ident(base, "ext_fn");
    let size_t = AstType::uint(abi.ptr_bits);
    let c_int = AstType::sint(32);
    let mk_param = |name: &str, ty: AstType| AstVar {
        name: name.to_string(),
        ty,
        type_id: None,
        stack_offset: None,
    };
    let (ret_ty, params, variadic) = match base {
        "printf" | "scanf" => (c_int, vec![mk_param("fmt", AstType::c_str())], true),
        "fprintf" | "fscanf" | "sscanf" | "sprintf" => (
            c_int,
            vec![
                mk_param(
                    "dst",
                    match base {
                        "sscanf" => AstType::c_str(),
                        "sprintf" => AstType::c_mut_str(),
                        _ => AstType::ptr(AstType::Void),
                    },
                ),
                mk_param("fmt", AstType::c_str()),
            ],
            true,
        ),
        "snprintf" | "vsnprintf" => (
            c_int,
            vec![
                mk_param("buf", AstType::c_mut_str()),
                mk_param("size", size_t),
                mk_param("fmt", AstType::c_str()),
            ],
            base == "snprintf",
        ),
        "strcpy" | "strcat" => (
            AstType::c_mut_str(),
            vec![
                mk_param("dst", AstType::c_mut_str()),
                mk_param("src", AstType::c_str()),
            ],
            false,
        ),
        "strncpy" | "strncat" => (
            AstType::c_mut_str(),
            vec![
                mk_param("dst", AstType::c_mut_str()),
                mk_param("src", AstType::c_str()),
                mk_param("n", size_t),
            ],
            false,
        ),
        "puts" | "atoi" => (c_int, vec![mk_param("s", AstType::c_str())], false),
        "atol" => (
            AstType::sint(abi.ptr_bits.max(32)),
            vec![mk_param("s", AstType::c_str())],
            false,
        ),
        "atoll" => (
            AstType::sint(64),
            vec![mk_param("s", AstType::c_str())],
            false,
        ),
        "atof" => (
            AstType::Float { bits: 64 },
            vec![mk_param("s", AstType::c_str())],
            false,
        ),
        "putchar" => (c_int.clone(), vec![mk_param("c", c_int)], false),
        "getchar" => (c_int, Vec::new(), false),
        "putc" | "fputc" | "ungetc" => (
            c_int.clone(),
            vec![
                mk_param("c", c_int),
                mk_param("stream", AstType::ptr(AstType::Void)),
            ],
            false,
        ),
        "getc" | "fgetc" | "fflush" | "fclose" | "fileno" => (
            c_int,
            vec![mk_param("stream", AstType::ptr(AstType::Void))],
            false,
        ),
        "fputs" => (
            c_int,
            vec![
                mk_param("s", AstType::c_str()),
                mk_param("stream", AstType::ptr(AstType::Void)),
            ],
            false,
        ),
        "fgets" => (
            AstType::c_mut_str(),
            vec![
                mk_param("s", AstType::c_mut_str()),
                mk_param("size", c_int),
                mk_param("stream", AstType::ptr(AstType::Void)),
            ],
            false,
        ),
        "fread" => (
            size_t.clone(),
            vec![
                mk_param("ptr", AstType::ptr(AstType::Void)),
                mk_param("size", size_t.clone()),
                mk_param("nmemb", size_t),
                mk_param("stream", AstType::ptr(AstType::Void)),
            ],
            false,
        ),
        "fwrite" => (
            size_t.clone(),
            vec![
                mk_param("ptr", AstType::const_ptr(AstType::Void)),
                mk_param("size", size_t.clone()),
                mk_param("nmemb", size_t),
                mk_param("stream", AstType::ptr(AstType::Void)),
            ],
            false,
        ),
        "strlen" => (size_t, vec![mk_param("s", AstType::c_str())], false),
        "strnlen" => (
            size_t.clone(),
            vec![mk_param("s", AstType::c_str()), mk_param("maxlen", size_t)],
            false,
        ),
        "strchr" | "strrchr" => (
            AstType::c_mut_str(),
            vec![mk_param("s", AstType::c_str()), mk_param("c", c_int)],
            false,
        ),
        "strstr" => (
            AstType::c_mut_str(),
            vec![
                mk_param("haystack", AstType::c_str()),
                mk_param("needle", AstType::c_str()),
            ],
            false,
        ),
        "memchr" | "memrchr" => (
            AstType::ptr(AstType::Void),
            vec![
                mk_param("s", AstType::const_ptr(AstType::Void)),
                mk_param("c", c_int),
                mk_param("n", size_t),
            ],
            false,
        ),
        "bcmp" => (
            c_int,
            vec![
                mk_param("s1", AstType::const_ptr(AstType::Void)),
                mk_param("s2", AstType::const_ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "bzero" => (
            AstType::Void,
            vec![
                mk_param("s", AstType::ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "bcopy" => (
            AstType::Void,
            vec![
                mk_param("src", AstType::const_ptr(AstType::Void)),
                mk_param("dst", AstType::ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "strtol" | "strtoul" | "strtoll" | "strtoull" => {
            let signed = matches!(base, "strtol" | "strtoll");
            let bits = if base.ends_with("ll") {
                64
            } else {
                abi.ptr_bits.max(32)
            };
            (
                AstType::Int { bits, signed },
                vec![
                    mk_param("nptr", AstType::c_str()),
                    mk_param("endptr", AstType::ptr(AstType::c_mut_str())),
                    mk_param("base", c_int),
                ],
                false,
            )
        }
        "perror" => (AstType::Void, vec![mk_param("s", AstType::c_str())], false),
        "strerror" => (AstType::c_mut_str(), vec![mk_param("errnum", c_int)], false),
        "strcmp" => (
            c_int,
            vec![
                mk_param("s1", AstType::c_str()),
                mk_param("s2", AstType::c_str()),
            ],
            false,
        ),
        "strncmp" => (
            c_int,
            vec![
                mk_param("s1", AstType::c_str()),
                mk_param("s2", AstType::c_str()),
                mk_param("n", size_t),
            ],
            false,
        ),
        "malloc" => (
            AstType::ptr(AstType::Void),
            vec![mk_param("size", size_t)],
            false,
        ),
        "calloc" => (
            AstType::ptr(AstType::Void),
            vec![mk_param("nmemb", size_t.clone()), mk_param("size", size_t)],
            false,
        ),
        "realloc" => (
            AstType::ptr(AstType::Void),
            vec![
                mk_param("ptr", AstType::ptr(AstType::Void)),
                mk_param("size", size_t),
            ],
            false,
        ),
        "free" => (
            AstType::Void,
            vec![mk_param("ptr", AstType::ptr(AstType::Void))],
            false,
        ),
        "memcpy" | "memmove" => (
            AstType::ptr(AstType::Void),
            vec![
                mk_param("dst", AstType::ptr(AstType::Void)),
                mk_param("src", AstType::const_ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "memset" => (
            AstType::ptr(AstType::Void),
            vec![
                mk_param("dst", AstType::ptr(AstType::Void)),
                mk_param("c", c_int),
                mk_param("n", size_t),
            ],
            false,
        ),
        "memcmp" => (
            c_int,
            vec![
                mk_param("s1", AstType::const_ptr(AstType::Void)),
                mk_param("s2", AstType::const_ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "exit" | "_exit" => (AstType::Void, vec![mk_param("status", c_int)], false),
        "abort" => (AstType::Void, Vec::new(), false),
        "__printf_chk" => (
            c_int.clone(),
            vec![mk_param("flag", c_int), mk_param("fmt", AstType::c_str())],
            true,
        ),
        "__aeabi_uidiv" | "__aeabi_uidivmod" | "__udivsi3" | "__umodsi3" => (
            AstType::uint(32),
            vec![
                mk_param("a", AstType::uint(32)),
                mk_param("b", AstType::uint(32)),
            ],
            false,
        ),
        "__aeabi_idiv" | "__aeabi_idivmod" | "__divsi3" | "__modsi3" => (
            AstType::sint(32),
            vec![
                mk_param("a", AstType::sint(32)),
                mk_param("b", AstType::sint(32)),
            ],
            false,
        ),
        "__aeabi_memcpy" | "__aeabi_memcpy4" | "__aeabi_memcpy8" | "__aeabi_memmove" => (
            AstType::Void,
            vec![
                mk_param("dst", AstType::ptr(AstType::Void)),
                mk_param("src", AstType::const_ptr(AstType::Void)),
                mk_param("n", size_t),
            ],
            false,
        ),
        "__aeabi_memset" => (
            AstType::Void,
            vec![
                mk_param("dst", AstType::ptr(AstType::Void)),
                mk_param("n", size_t),
                mk_param("c", c_int),
            ],
            false,
        ),
        _ => {
            let entry = crate::stdlib_archive::lookup_stdlib_entry(base)?;
            let ps = entry
                .params
                .iter()
                .enumerate()
                .map(|(i, t)| mk_param(&format!("a{}", i + 1), t.to_ast(abi.ptr_bits)))
                .collect();
            (entry.ret.to_ast(abi.ptr_bits), ps, entry.variadic)
        }
    };
    Some(RecoveredProto {
        name: clean,
        ret_ty,
        ret_type_id: None,
        params,
        variadic,
        calling_conv: abi.name.clone(),
        is_authoritative: false,
    })
}

/// Return `true` when `entry` on AArch64 has a DWARF prototype returning a non-HFA aggregate
/// strictly larger than 16 bytes with no by-value aggregate parameters (passed via hidden `x8`).
pub(crate) fn is_aarch64_sret_func(view: &ProgramView, entry: Address) -> bool {
    if view.arch() != gndli_core::ArchId::Aarch64 {
        return false;
    }
    let Some(func) = view.function_at(entry) else {
        return false;
    };
    let Some(sig_id) = func.signature else {
        return false;
    };
    let store = view.types();
    let rsig = store.resolve_typedefs(sig_id).unwrap_or(sig_id);
    let Some(gndli_core::TypeDef::FuncProto {
        ret,
        params,
        variadic: false,
        ..
    }) = view.get_type(rsig)
    else {
        return false;
    };
    is_by_val_aggregate(store, *ret)
        && !gndli_ir::is_aarch64_hfa(store, *ret)
        && params.iter().all(|p| {
            !is_by_val_aggregate(store, p.ty) || gndli_ir::is_aarch64_byref_agg(store, p.ty)
        })
        && matches!(store.size_of(*ret), Ok(Some(sz)) if sz > 16)
}

/// Resolve a callee prototype whose DWARF return type is a large by-value aggregate (`sret`),
/// synthesizing the ABI-mandated hidden pointer output parameter at index 0 (for SysV x86_64,
/// RISC-V, and ARM/Thumb; AArch64 uses dedicated `x8` so its arg count stays unchanged).
pub(crate) fn resolve_sret_proto(
    view: &ProgramView,
    addr: Option<Address>,
    name: &str,
    abi: &AbiInfo,
) -> Option<RecoveredProto> {
    let func = addr
        .and_then(|a| view.function_at(a))
        .or_else(|| view.function_by_name(name))?;
    let sig_id = func.signature?;
    let gndli_core::TypeDef::FuncProto {
        ret,
        params,
        variadic,
        calling_conv,
    } = view.get_type(sig_id)?
    else {
        return None;
    };
    if *variadic || !is_by_val_aggregate(view.types(), *ret) {
        return None;
    }
    let is_a64 = view.arch() == gndli_core::ArchId::Aarch64;
    if params.iter().any(|p| {
        is_by_val_aggregate(view.types(), p.ty)
            && !(is_a64 && gndli_ir::is_aarch64_byref_agg(view.types(), p.ty))
    }) {
        return None;
    }
    let ptr_bytes = u64::from((abi.ptr_bits / 8).max(4));
    match view.types().size_of(*ret) {
        Ok(Some(s)) if s > ptr_bytes * 2 => {}
        _ => return None,
    }
    if view.arch() == gndli_core::ArchId::Aarch64 && gndli_ir::is_aarch64_hfa(view.types(), *ret) {
        return None;
    }
    let mut ast_params = Vec::with_capacity(params.len() + 1);
    let ret_ast = crate::export_types::type_id_to_ast(view.types(), *ret);
    ast_params.push(AstVar {
        name: "sret_out".to_string(),
        ty: AstType::ptr(ret_ast.clone()),
        type_id: Some(*ret),
        stack_offset: None,
    });
    for (i, p) in params.iter().enumerate() {
        let raw_ty = crate::export_types::type_id_to_ast(view.types(), p.ty);
        let is_byref = is_a64 && gndli_ir::is_aarch64_byref_agg(view.types(), p.ty);
        let param_ty = if is_byref {
            AstType::ptr(raw_ty)
        } else {
            raw_ty
        };
        ast_params.push(AstVar {
            name: p
                .name
                .as_deref()
                .map(|n| sanitize_c_ident(n, &format!("param_{}", i + 1)))
                .unwrap_or_else(|| format!("param_{}", i + 1)),
            ty: param_ty,
            type_id: (!is_byref).then_some(p.ty),
            stack_offset: None,
        });
    }
    Some(RecoveredProto {
        name: sanitize_c_ident(&func.name, &format!("sub_{:x}", func.entry.offset)),
        ret_ty: if view.arch() == gndli_core::ArchId::Aarch64 {
            AstType::Void
        } else {
            AstType::ptr(ret_ast)
        },
        ret_type_id: Some(*ret),
        params: ast_params,
        variadic: false,
        calling_conv: calling_conv.clone().unwrap_or_else(|| abi.name.clone()),
        is_authoritative: true,
    })
}

/// If `callee_name` is a known `printf`/`scanf`-family variadic function, return the
/// 0-based argument index of its format string (e.g. `0` for `printf`, `1` for `fprintf`,
/// `2` for `snprintf`).
#[must_use]
pub fn variadic_fmt_arg_index(callee_name: &str) -> Option<usize> {
    let base = callee_name
        .split('@')
        .next()
        .unwrap_or(callee_name)
        .trim_start_matches('_');
    match base {
        "printf" | "scanf" | "wprintf" | "wscanf" => Some(0),
        "fprintf" | "dprintf" | "sprintf" | "fscanf" | "sscanf" | "printf_chk" => Some(1),
        "snprintf" | "fprintf_chk" | "sprintf_chk" => Some(2),
        "snprintf_chk" => Some(3),
        _ => None,
    }
}

/// Return `true` if `callee_name` is in the `scanf` family (arguments are output pointers).
#[must_use]
pub fn is_scanf_family(callee_name: &str) -> bool {
    let base = callee_name
        .split('@')
        .next()
        .unwrap_or(callee_name)
        .trim_start_matches('_');
    matches!(base, "scanf" | "fscanf" | "sscanf" | "wscanf")
}

/// Parse a C `printf`- or `scanf`-style format string and return the exact ordered list of
/// trailing variadic argument types (excluding the format string itself).
///
/// Handles `%%`, flags, width (`*`), precision (`.*`), length modifiers
/// (`hh`/`h`/`l`/`ll`/`j`/`z`/`t`/`L`), and conversion specifiers
/// (`d`/`i`/`u`/`o`/`x`/`X`/`f`/`F`/`e`/`E`/`g`/`G`/`a`/`A`/`c`/`s`/`p`/`n`).
#[must_use]
pub fn parse_format_string(fmt: &str, is_scanf: bool, ptr_bits: u16) -> Vec<AstType> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Len {
        None,
        Hh,
        H,
        L,
        Ll,
        Z,
        BigL,
    }

    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut args = Vec::new();
    let long_bits = ptr_bits.max(32);

    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            i += 1;
            continue;
        }

        // Scanf assignment-suppression `*`.
        let mut suppressed = false;
        if is_scanf && bytes[i] == b'*' {
            suppressed = true;
            i += 1;
        }

        // Flags.
        if !is_scanf {
            while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0' | b'\'') {
                i += 1;
            }
        }

        // Field width.
        if i < bytes.len() && bytes[i] == b'*' && !is_scanf {
            args.push(AstType::sint(32));
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }

        // Precision.
        if !is_scanf && i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                args.push(AstType::sint(32));
                i += 1;
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
        }

        // Length modifier.
        let len = if i + 1 < bytes.len() && bytes[i] == b'h' && bytes[i + 1] == b'h' {
            i += 2;
            Len::Hh
        } else if i < bytes.len() && bytes[i] == b'h' {
            i += 1;
            Len::H
        } else if i + 1 < bytes.len() && bytes[i] == b'l' && bytes[i + 1] == b'l' {
            i += 2;
            Len::Ll
        } else if i < bytes.len() && bytes[i] == b'l' {
            i += 1;
            Len::L
        } else if i < bytes.len() && matches!(bytes[i], b'z' | b't' | b'j') {
            let is_j = bytes[i] == b'j';
            i += 1;
            if is_j { Len::Ll } else { Len::Z }
        } else if i < bytes.len() && bytes[i] == b'L' {
            i += 1;
            Len::BigL
        } else {
            Len::None
        };

        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;

        if suppressed {
            continue;
        }

        let ty = match spec {
            b'd' | b'i' => {
                let base = match len {
                    Len::Hh => AstType::sint(if is_scanf { 8 } else { 32 }),
                    Len::H => AstType::sint(if is_scanf { 16 } else { 32 }),
                    Len::None => AstType::sint(32),
                    Len::L | Len::Z => AstType::sint(long_bits),
                    Len::Ll | Len::BigL => AstType::sint(64),
                };
                if is_scanf { AstType::ptr(base) } else { base }
            }
            b'u' | b'o' | b'x' | b'X' => {
                let base = match len {
                    Len::Hh => AstType::uint(if is_scanf { 8 } else { 32 }),
                    Len::H => AstType::uint(if is_scanf { 16 } else { 32 }),
                    Len::None => AstType::uint(32),
                    Len::L | Len::Z => AstType::uint(long_bits),
                    Len::Ll | Len::BigL => AstType::uint(64),
                };
                if is_scanf { AstType::ptr(base) } else { base }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                if is_scanf {
                    let bits = match len {
                        Len::L | Len::Ll | Len::BigL => 64,
                        _ => 32,
                    };
                    AstType::ptr(AstType::Float { bits })
                } else {
                    // Default argument promotion widens `float` to `double` in `printf`.
                    AstType::Float { bits: 64 }
                }
            }
            b'c' => {
                if is_scanf {
                    AstType::c_mut_str()
                } else {
                    AstType::sint(32)
                }
            }
            b's' => {
                if is_scanf {
                    AstType::c_mut_str()
                } else {
                    AstType::c_str()
                }
            }
            b'p' => {
                if is_scanf {
                    AstType::ptr(AstType::ptr(AstType::Void))
                } else {
                    AstType::const_ptr(AstType::Void)
                }
            }
            b'n' => AstType::ptr(AstType::sint(32)),
            _ => continue,
        };
        args.push(ty);
    }

    args
}

/// Return `true` if `tid` resolves to a by-value aggregate (`Struct`, `Union`, `Array`, or
/// `Opaque`) that cannot be passed directly in a scalar register-level C11 prototype.
pub(crate) fn is_by_val_aggregate(store: &gndli_core::TypeStore, tid: gndli_core::TypeId) -> bool {
    let resolved = match store.resolve_typedefs(tid) {
        Ok(r) => r,
        Err(_e) => tid,
    };
    matches!(
        store.get(resolved),
        Some(
            gndli_core::TypeDef::Struct { .. }
                | gndli_core::TypeDef::Union { .. }
                | gndli_core::TypeDef::Array { .. }
                | gndli_core::TypeDef::Opaque { .. }
        )
    )
}

/// Convenience helper: given a variadic call targeting `callee_name` with constant format
/// string pointer `fmt_addr`, read the RO format string from `view` and return the parsed
/// trailing argument types.
#[must_use]
pub fn recover_variadic_args(
    view: &ProgramView,
    callee_name: &str,
    fmt_addr: Address,
    ptr_bits: u16,
) -> Option<Vec<AstType>> {
    let _idx = variadic_fmt_arg_index(callee_name)?;
    let fmt = read_ro_c_string(view, fmt_addr)?;
    Some(parse_format_string(
        &fmt,
        is_scanf_family(callee_name),
        ptr_bits,
    ))
}

/// Deterministic trivial-function classifier operating on a single [`LiftedFunction`].
#[must_use]
pub fn classify_trivial_lifted(
    lifted: &LiftedFunction,
    view: &ProgramView,
    isa: &CompiledIsa,
    abi: &AbiInfo,
) -> TrivialKind {
    if let Some(func) = view.function_at(lifted.entry)
        && func.is_thunk
    {
        return TrivialKind::PltStub {
            target: single_branch_target(lifted),
        };
    }
    if view
        .symbols_at(lifted.entry)
        .iter()
        .any(|s| s.kind == SymbolKind::Import)
    {
        return TrivialKind::PltStub { target: None };
    }
    if let Some(seg) = view.segment_at(lifted.entry)
        && seg.name.contains("plt")
    {
        return TrivialKind::PltStub {
            target: single_branch_target(lifted),
        };
    }

    if lifted.blocks.len() != 1 {
        return TrivialKind::Normal;
    }
    let Some(bb) = lifted.blocks.values().next() else {
        return TrivialKind::Normal;
    };

    // Single-jump thunk: <= 3 instructions (e.g. `endbr64; jmp target` or `adrp; add; br`).
    if bb.insts.len() <= 3 {
        let has_branch_only = bb
            .edges
            .iter()
            .all(|e| matches!(e.kind, CfgEdgeKind::Branch | CfgEdgeKind::Indirect));
        if has_branch_only && !bb.edges.is_empty() {
            let target = bb.edges.iter().find_map(|e| e.target);
            if bb.edges.iter().any(|e| e.kind == CfgEdgeKind::Indirect) {
                return TrivialKind::PltStub { target };
            }
            if target != Some(lifted.entry) {
                return TrivialKind::JumpThunk { target };
            }
        }
    }

    // Must end cleanly in `Return`.
    if !bb.edges.iter().any(|e| e.kind == CfgEdgeKind::Return) {
        return TrivialKind::Normal;
    }

    // Count meaningful P-Code ops (ignoring `Copy`, `Branch`, `Return`, SP adjustments).
    let sp_vn = isa.info().sp_varnode();
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut has_call = false;
    let mut other_ops = 0usize;
    for inst in &bb.insts {
        for op in &inst.decoded.ops {
            let writes_sp = op.output == sp_vn;
            let reads_sp_only =
                sp_vn.is_some() && op.op == PcodeOp::Load && op.inputs.get(1) == sp_vn.as_ref();
            match op.op {
                PcodeOp::Return | PcodeOp::Branch => {}
                PcodeOp::Call | PcodeOp::CallInd | PcodeOp::CallOther => has_call = true,
                PcodeOp::Load if reads_sp_only => {}
                PcodeOp::Load => loads.push(op),
                PcodeOp::Store => stores.push(op),
                PcodeOp::Copy if writes_sp => {}
                PcodeOp::IntAdd | PcodeOp::IntSub if writes_sp => {}
                _ if !writes_sp => other_ops += 1,
                _ => {}
            }
        }
    }
    if has_call {
        return TrivialKind::Normal;
    }
    if loads.is_empty() && stores.is_empty() && other_ops == 0 {
        return TrivialKind::Nop;
    }

    // Trivial getter: 1 load from arg0 (+ optional const offset), 0 stores, into ret0.
    if loads.len() == 1 && stores.is_empty() && bb.insts.len() <= 3 {
        let ld = loads[0];
        if let (Some(out), Some(&addr_vn)) = (ld.output, ld.inputs.get(1))
            && abi.int_ret_index(isa, out) == Some(0)
        {
            if abi.int_arg_index(isa, addr_vn) == Some(0) {
                return TrivialKind::Getter {
                    offset: 0,
                    size: out.size,
                };
            }
            if let Some(off) = find_arg0_plus_const(bb, isa, abi, addr_vn) {
                return TrivialKind::Getter {
                    offset: off,
                    size: out.size,
                };
            }
        }
    }

    // Trivial 64-bit pair-return getter on 32-bit ISAs (e.g. AAPCS `ldrd r0, r1, [r0, #off]` or
    // two 4-byte loads into `r0` and `r1` at adjacent offsets `off` and `off + 4`). On both LE
    // and BE 32-bit ABIs (AAPCS, MIPS O32, PPC32), `ret0` holds the word at `base + 0` and `ret1`
    // holds the word at `base + 4`.
    if abi.ptr_bits == 32
        && loads.len() == 2
        && stores.is_empty()
        && bb.insts.len() <= 4
        && let Some(off) = match_pair_getter_offset(bb, loads[0], loads[1], isa, abi)
    {
        return TrivialKind::Getter {
            offset: off,
            size: 8,
        };
    }

    // Trivial setter: 0 loads, 1 store of arg1 into arg0 (+ optional const offset).
    if loads.is_empty() && stores.len() == 1 && bb.insts.len() <= 3 {
        let st = stores[0];
        if let (Some(&addr_vn), Some(&val_vn)) = (st.inputs.get(1), st.inputs.get(2))
            && abi.int_arg_index(isa, val_vn) == Some(1)
        {
            if abi.int_arg_index(isa, addr_vn) == Some(0) {
                return TrivialKind::Setter {
                    offset: 0,
                    size: val_vn.size,
                };
            }
            if let Some(off) = find_arg0_plus_const(bb, isa, abi, addr_vn) {
                return TrivialKind::Setter {
                    offset: off,
                    size: val_vn.size,
                };
            }
        }
    }

    TrivialKind::Normal
}

fn single_branch_target(lifted: &LiftedFunction) -> Option<Address> {
    if lifted.blocks.len() != 1 {
        return None;
    }
    lifted
        .blocks
        .values()
        .next()?
        .edges
        .iter()
        .find_map(|e| e.target)
}

fn find_arg0_plus_const(
    bb: &gndli_lift::BasicBlock,
    isa: &CompiledIsa,
    abi: &AbiInfo,
    target: Varnode,
) -> Option<u64> {
    let const_space = isa.info().const_space;
    for inst in &bb.insts {
        for op in &inst.decoded.ops {
            if op.output == Some(target) && op.op == PcodeOp::IntAdd && op.inputs.len() == 2 {
                let (a, b) = (op.inputs[0], op.inputs[1]);
                if abi.int_arg_index(isa, a) == Some(0) && b.space == const_space {
                    return Some(b.offset);
                }
                if abi.int_arg_index(isa, b) == Some(0) && a.space == const_space {
                    return Some(a.offset);
                }
            }
        }
    }
    None
}

fn match_pair_getter_offset(
    bb: &gndli_lift::BasicBlock,
    ld0: &gndli_sleigh::PcodeInst,
    ld1: &gndli_sleigh::PcodeInst,
    isa: &CompiledIsa,
    abi: &AbiInfo,
) -> Option<u64> {
    let info = isa.info();
    let default_ram = info.default_space.0 as u64;
    let unique_space = info.unique_space;
    let sp_vn = info.sp_varnode();
    let (Some(o0), Some(&s0), Some(&a0)) = (ld0.output, ld0.inputs.first(), ld0.inputs.get(1))
    else {
        return None;
    };
    let (Some(o1), Some(&s1), Some(&a1)) = (ld1.output, ld1.inputs.first(), ld1.inputs.get(1))
    else {
        return None;
    };
    if o0.size != 4 || o1.size != 4 || s0.offset != default_ram || s1.offset != default_ram {
        return None;
    }
    let r0 = abi.int_ret_index(isa, o0);
    let r1 = abi.int_ret_index(isa, o1);
    if !matches!((r0, r1), (Some(0), Some(1)) | (Some(1), Some(0))) {
        return None;
    }
    // Verify the block contains no non-address arithmetic, no overwrites of `arg0` before `ld1`
    // (or `ld0` overwriting `arg0` before `a1` is computed), and no writes to `o0`/`o1` after
    // their respective loads (rejecting e.g. `add r0, r0, #1`).
    let mut seen_ld0 = false;
    let mut seen_ld1 = false;
    let mut a1_before_ld0 = false;
    let mut addr_defs = 0usize;
    let mut defined_uniques: [Option<Varnode>; 2] = [None, None];
    let mut unique_offs: [Option<u64>; 2] = [None, None];
    let mut captured_off0: Option<u64> = None;
    let mut captured_off1: Option<u64> = None;
    let const_space = info.const_space;
    let same_reg = |a: Varnode, b: Varnode| -> bool {
        a.space == b.space
            && a.offset < b.offset.saturating_add(u64::from(b.size))
            && b.offset < a.offset.saturating_add(u64::from(a.size))
    };
    let lookup_addr_off =
        |addr_vn: Varnode, defs: &[Option<Varnode>; 2], offs: &[Option<u64>; 2]| -> Option<u64> {
            if abi.int_arg_index(isa, addr_vn) == Some(0) {
                return Some(0);
            }
            for idx in (0..2).rev() {
                if defs[idx] == Some(addr_vn) {
                    return offs[idx];
                }
            }
            None
        };
    for inst in &bb.insts {
        for op in &inst.decoded.ops {
            if core::ptr::eq(op, ld0) {
                captured_off0 = lookup_addr_off(a0, &defined_uniques, &unique_offs);
                seen_ld0 = true;
                continue;
            }
            if core::ptr::eq(op, ld1) {
                captured_off1 = lookup_addr_off(a1, &defined_uniques, &unique_offs);
                seen_ld1 = true;
                continue;
            }
            let writes_sp = op.output == sp_vn;
            let reads_sp_load =
                sp_vn.is_some() && op.op == PcodeOp::Load && op.inputs.get(1) == sp_vn.as_ref();
            if let Some(out) = op.output {
                if (seen_ld0 && same_reg(out, o0)) || (seen_ld1 && same_reg(out, o1)) {
                    return None;
                }
                if !seen_ld1 && abi.int_arg_index(isa, out) == Some(0) {
                    return None;
                }
            }
            match op.op {
                PcodeOp::Return | PcodeOp::Branch => {}
                PcodeOp::Load if reads_sp_load => {}
                PcodeOp::Copy | PcodeOp::IntAdd | PcodeOp::IntSub if writes_sp => {}
                PcodeOp::IntAdd
                    if !seen_ld1
                        && op.output.is_some_and(|out| out.space == unique_space)
                        && addr_defs < 2 =>
                {
                    let out = op.output?;
                    // Guard against a second `IntAdd` overwriting/overlapping an already-defined
                    // `a0`/`a1` `unique` offset (e.g. synthetic or reused-`unique` P-Code) before
                    // its load, or partially overlapping any prior address temporary.
                    for prev in defined_uniques.iter().flatten() {
                        if same_reg(*prev, out) {
                            let reused_after_ld0 =
                                seen_ld0 && *prev == out && out == a1 && !a1_before_ld0;
                            if !reused_after_ld0 {
                                return None;
                            }
                        }
                    }
                    let off = if op.inputs.len() == 2 {
                        let (ia, ib) = (op.inputs[0], op.inputs[1]);
                        if abi.int_arg_index(isa, ia) == Some(0) && ib.space == const_space {
                            Some(ib.offset)
                        } else if abi.int_arg_index(isa, ib) == Some(0) && ia.space == const_space {
                            Some(ia.offset)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if !seen_ld0 && out == a1 {
                        a1_before_ld0 = true;
                    } else if seen_ld0 && same_reg(out, a1) {
                        a1_before_ld0 = false;
                    }
                    defined_uniques[addr_defs] = Some(out);
                    unique_offs[addr_defs] = off;
                    addr_defs += 1;
                }
                _ => return None,
            }
        }
    }
    if abi.int_arg_index(isa, o0) == Some(0) && !a1_before_ld0 {
        return None;
    }
    let (off0, off1) = (captured_off0?, captured_off1?);
    let (base, next) = if r0 == Some(0) {
        (off0, off1)
    } else {
        (off1, off0)
    };
    (base.checked_add(4) == Some(next)).then_some(base)
}

pub(crate) fn is_float_reg_name(lower: &str) -> bool {
    let has_digit_suffix = |prefix: &str| {
        lower
            .strip_prefix(prefix)
            .is_some_and(|r| r.as_bytes().first().is_some_and(u8::is_ascii_digit))
    };
    has_digit_suffix("xmm")
        || has_digit_suffix("ymm")
        || has_digit_suffix("zmm")
        || has_digit_suffix("st")
        || has_digit_suffix("mm")
        || has_digit_suffix("fa")
        || has_digit_suffix("ft")
        || has_digit_suffix("fs")
        || has_digit_suffix("f")
        || has_digit_suffix("q")
        || has_digit_suffix("d")
        || has_digit_suffix("v")
        || (lower.starts_with('s')
            && !matches!(
                lower,
                "sp" | "s0"
                    | "s1"
                    | "s2"
                    | "s3"
                    | "s4"
                    | "s5"
                    | "s6"
                    | "s7"
                    | "s8"
                    | "s9"
                    | "s10"
                    | "s11"
            )
            && has_digit_suffix("s"))
}
