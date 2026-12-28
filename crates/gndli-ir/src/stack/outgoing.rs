//! Outgoing stack-argument window sizing at call sites for stack-slot promotion, using callee
//! prototypes, known libc arities, RO format strings, and the `.cspec` stack alignment
//! ([`gndli_sleigh::CallingConvSpec::stack_align`]).

use std::collections::BTreeMap;

use gndli_core::{Address, ArchId, ProgramView, TypeDef};
use gndli_sleigh::CompiledIsa;

use super::is_aggregate_tid;
use crate::ir::{CallTarget, ExprId, MidFunc, ValueId};

/// Conservative outgoing stack-argument window (bytes) when the callee ABI is unknown.
const DEFAULT_OUTGOING_ARG_WINDOW: i64 = 64;
/// Minimum slack (bytes) added past the last outgoing stack-argument slot, covering the
/// historical hardcoded 8-byte pad used when `.cspec` declares no stack alignment.
const MIN_OUTGOING_ARG_SLACK: i64 = 8;

/// Per-function context shared by [`call_outgoing_arg_window`] queries.
pub(super) struct OutgoingArgCtx<'a> {
    pub(super) func: &'a MidFunc,
    pub(super) view: Option<&'a ProgramView>,
    pub(super) isa: Option<&'a CompiledIsa>,
    pub(super) defs: &'a BTreeMap<ValueId, ExprId>,
    pub(super) plt_cache: BTreeMap<Address, Option<String>>,
    /// Default `.cspec` prototype stack-parameter alignment in bytes, if declared and non-zero.
    pub(super) stack_align: Option<i64>,
}

/// Stack-parameter slot alignment (bytes) from the ISA's default `.cspec` prototype
/// ([`gndli_sleigh::CallingConvSpec::stack_align`]); `None` when absent or zero.
pub(super) fn cspec_stack_align(isa: Option<&CompiledIsa>) -> Option<i64> {
    isa.and_then(CompiledIsa::default_calling_conv)
        .and_then(|cc| cc.stack_align)
        .filter(|&a| a > 0)
        .map(i64::from)
}

/// Outgoing stack-argument window (bytes) needed past `call_sp` for `n_stack_slots` spilled
/// integer arguments. Uses the `.cspec` stack alignment as slot granularity when declared,
/// falling back to the pointer width (and the historical 8-byte slack) otherwise.
fn stack_arg_window(n_stack_slots: usize, ptr_bytes: i64, stack_align: Option<i64>) -> i64 {
    let slot = stack_align.map_or(ptr_bytes, |a| a.max(ptr_bytes));
    i64::try_from(n_stack_slots)
        .unwrap_or(i64::MAX)
        .saturating_mul(slot)
        .saturating_add(slot.max(MIN_OUTGOING_ARG_SLACK))
}

pub(super) fn call_outgoing_arg_window(
    ctx: &mut OutgoingArgCtx<'_>,
    target: &CallTarget,
    args: &[ExprId],
) -> i64 {
    let default_win = DEFAULT_OUTGOING_ARG_WINDOW;
    let (func, isa, defs) = (ctx.func, ctx.isa, ctx.defs);
    let (Some(v), CallTarget::Direct(addr)) = (ctx.view, target) else {
        return default_win;
    };
    let (max_int, max_flt, ptr_bytes): (usize, usize, i64) = match v.arch() {
        ArchId::X86_64 => (6, 8, 8),
        ArchId::Aarch64 | ArchId::Riscv64 => (8, 8, 8),
        ArchId::Riscv32 => (8, 8, 4),
        ArchId::Arm | ArchId::Thumb => (4, 0, 4),
        _ => return default_win,
    };
    let types = v.types();
    if let Some(frec) = v.function_at(*addr)
        && let Some(sig_id) = frec.signature
    {
        let rsig = match types.resolve_typedefs(sig_id) {
            Ok(r) => r,
            Err(_err) => sig_id,
        };
        if let Some(TypeDef::FuncProto {
            params, variadic, ..
        }) = types.get(rsig)
            && !variadic
            && params.iter().all(|p| !is_aggregate_tid(types, p.ty))
        {
            let mut int_n = 0usize;
            let mut flt_n = 0usize;
            for p in params {
                let pr = match types.resolve_typedefs(p.ty) {
                    Ok(r) => r,
                    Err(_err) => p.ty,
                };
                if matches!(types.get(pr), Some(TypeDef::Float { .. })) {
                    flt_n += 1;
                } else {
                    let sz = match types.size_of(pr) {
                        Ok(Some(s)) => s,
                        Ok(None) => ptr_bytes as u64,
                        Err(_err) => ptr_bytes as u64,
                    };
                    if ptr_bytes == 4 && sz > 4 {
                        int_n = ((int_n + 1) & !1) + 2;
                    } else {
                        int_n += 1;
                    }
                }
            }
            if flt_n <= max_flt {
                if int_n <= max_int {
                    return 0;
                }
                return stack_arg_window(int_n - max_int, ptr_bytes, ctx.stack_align);
            }
        }
    }
    let mut cand_names: Vec<String> = Vec::new();
    if let Some(f) = v.function_at(*addr)
        && !f.name.is_empty()
        && !f.name.starts_with("sub_")
    {
        cand_names.push(f.name.clone());
    }
    for s in v.symbols_at(*addr) {
        if !s.name.is_empty() && !s.name.starts_with('$') {
            cand_names.push(s.name.clone());
        }
    }
    if let Some(ci) = isa
        && let Some(plt_name) = ctx
            .plt_cache
            .entry(*addr)
            .or_insert_with(|| crate::plt::resolve_plt_symbol_name(v, ci, *addr))
            .clone()
    {
        cand_names.push(plt_name);
    }
    for raw in &cand_names {
        let base = raw.split('@').next().unwrap_or(raw.as_str());
        if let Some(arity) = known_libc_int_arity(base) {
            return if arity <= max_int { 0 } else { default_win };
        }
        if let Some(fmt_idx) = fmt_arg_index(base)
            && let Some(&fmt_expr) = args.get(fmt_idx)
            && let Some((int_specs, flt_specs)) =
                crate::plt::count_ro_fmt_args(func, v, defs, fmt_expr, ptr_bytes == 4)
            && fmt_idx + 1 + int_specs <= max_int
            && flt_specs <= max_flt
        {
            return 0;
        }
    }
    default_win
}

fn known_libc_int_arity(name: &str) -> Option<usize> {
    Some(match name {
        "rand" => 0,
        "malloc" | "free" | "strlen" | "strdup" | "puts" | "putchar" | "fflush" | "fclose"
        | "ftell" | "perror" | "atoi" | "atol" | "atoll" | "exit" | "_exit" | "_Exit" | "abort"
        | "getenv" | "system" | "srand" | "abs" | "labs" | "close" | "__stack_chk_fail" => 1,
        "calloc" | "realloc" | "strcmp" | "strcpy" | "strcat" | "strchr" | "strrchr" | "strstr"
        | "fputs" | "fputc" | "fopen" | "__aeabi_uidiv" | "__aeabi_idiv" | "__aeabi_uidivmod"
        | "__aeabi_idivmod" | "__udivsi3" | "__divsi3" | "__umodsi3" | "__modsi3" => 2,
        "memcpy" | "memmove" | "memset" | "memcmp" | "strnlen" | "strncmp" | "strncpy"
        | "strncat" | "fseek" | "strtol" | "strtoul" | "strtoll" | "strtoull" | "read"
        | "write" | "open" | "__aeabi_memcpy" | "__aeabi_memcpy4" | "__aeabi_memcpy8"
        | "__aeabi_memmove" | "__aeabi_memset" | "__aeabi_memclr" | "__aeabi_memclr4"
        | "__aeabi_memclr8" => 3,
        "fread" | "fwrite" | "qsort" | "__memcpy_chk" | "__memmove_chk" | "__memset_chk"
        | "__strcpy_chk" | "__strncpy_chk" | "__aeabi_uldivmod" | "__aeabi_ldivmod"
        | "__udivdi3" | "__divdi3" | "__umoddi3" | "__moddi3" => 4,
        "bsearch" => 5,
        _ => return None,
    })
}

fn fmt_arg_index(name: &str) -> Option<usize> {
    match name {
        "printf" => Some(0),
        "fprintf" | "sprintf" | "__printf_chk" => Some(1),
        "snprintf" | "__fprintf_chk" | "__sprintf_chk" => Some(2),
        "__snprintf_chk" => Some(3),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use gndli_sleigh::CompileConfig;

    use super::*;

    const PTR64: i64 = 8;
    const PTR32: i64 = 4;
    const ALIGN16: i64 = 16;
    const MINI_SLASPEC: &str = "define endian=little;\ndefine alignment=1;\n\
        define space ram type=ram_space size=4 default;\n\
        define space register type=register_space size=4;\n\
        define register offset=0 size=4 [ r0 ];\n\
        define token op(8) opc=(0,7);\n:nop is opc=0x00 { }\n";

    #[test]
    fn stack_arg_window_falls_back_to_pointer_width_and_legacy_slack() {
        // Absent `.cspec` alignment keeps the historical `n * ptr + 8` window exactly.
        assert_eq!(
            stack_arg_window(1, PTR64, None),
            PTR64 + MIN_OUTGOING_ARG_SLACK
        );
        assert_eq!(
            stack_arg_window(3, PTR32, None),
            3 * PTR32 + MIN_OUTGOING_ARG_SLACK
        );
        // A declared alignment no wider than the pointer changes nothing.
        assert_eq!(
            stack_arg_window(2, PTR64, Some(PTR32)),
            stack_arg_window(2, PTR64, None)
        );
    }

    #[test]
    fn stack_arg_window_honors_wider_cspec_stack_align() {
        // 16-byte stack slots widen both the per-argument stride and the trailing slack.
        assert_eq!(stack_arg_window(2, PTR64, Some(ALIGN16)), 3 * ALIGN16);
        assert_eq!(stack_arg_window(usize::MAX, PTR64, Some(ALIGN16)), i64::MAX);
    }

    #[test]
    fn cspec_stack_align_is_none_without_compiler_spec() {
        let isa =
            CompiledIsa::from_slaspec_str("t.slaspec", MINI_SLASPEC, CompileConfig::default())
                .expect("compile");
        assert_eq!(cspec_stack_align(Some(&isa)), None);
        assert_eq!(cspec_stack_align(None), None);
    }

    #[test]
    fn cspec_stack_align_reads_default_prototype() {
        let mk = |align: Option<u32>| {
            let cc = gndli_sleigh::CallingConvSpec {
                name: "default".into(),
                is_default: true,
                stack_pointer: Some("r0".into()),
                stack_shift: 0,
                stack_align: align,
                extrapop: Some(0),
                return_address: Vec::new(),
                params: Vec::new(),
                returns: Vec::new(),
                killed_by_call: Vec::new(),
                unaffected: Vec::new(),
            };
            let mut prototypes = BTreeMap::new();
            prototypes.insert("default".to_string(), cc.clone());
            let cspec = gndli_sleigh::CompilerSpec {
                stack_pointer: None,
                return_address: Vec::new(),
                default_proto: Some(cc),
                prototypes,
                call_fixups: Vec::new(),
                call_other_fixups: Vec::new(),
            };
            let cfg = CompileConfig {
                compiler_spec: Some(cspec),
                ..CompileConfig::default()
            };
            CompiledIsa::from_slaspec_str("t.slaspec", MINI_SLASPEC, cfg).expect("compile")
        };
        assert_eq!(cspec_stack_align(Some(&mk(Some(16)))), Some(ALIGN16));
        assert_eq!(cspec_stack_align(Some(&mk(Some(0)))), None);
        assert_eq!(cspec_stack_align(Some(&mk(None))), None);
    }
}
