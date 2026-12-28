//! Tier-2 stripped-binary allocator hint discovery (`--deep-alloc-detect`), including direct
//! `PcodeOp::CallOther` Linux ABI syscall number recognition when libc symbols are absent.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{AddressSpaceId, ArchId, Perms, ProgramView};
use gndli_emu::StrippedFnHint;
use gndli_lift::{LiftCache, Lifter, lift_function};
use gndli_sleigh::{CompiledIsa, IsaInfo, PcodeInst, PcodeOp, UserOpId};

/// Maximum number of executable functions inspected when `deep_alloc_detect` is enabled.
const MAX_DEEP_ALLOC_SCAN_FUNCS: usize = 512;

/// Maximum number of basic blocks scanned per function for `deep_alloc_detect` hints.
const MAX_DEEP_ALLOC_SCAN_BLOCKS: usize = 32;

const ALIGN_ADD_15: u64 = 15;
const ALIGN_MASK_LOW_4: u64 = 0xf;
const HEADER_SUB_8: u64 = 8;
const HEADER_SUB_16: u64 = 16;

/// x86/x86_64 Linux legacy software-interrupt syscall vector (`int 0x80`).
const X86_LINUX_SYSCALL_VECTOR: u64 = 0x80;

/// ARM/Thumb Linux EABI software-interrupt syscall vector (`svc #0` / `swi #0`).
const ARM_LINUX_SYSCALL_VECTOR: u64 = 0;

// Linux ABI syscall numbers for `brk` / `mmap` / `mmap2` / `munmap`.
const X86_64_NR_MMAP: u64 = 9;
const X86_64_NR_MUNMAP: u64 = 11;
const X86_64_NR_BRK: u64 = 12;

const X86_NR_BRK: u64 = 45;
const X86_NR_MMAP: u64 = 90;
const X86_NR_MUNMAP: u64 = 91;
const X86_NR_MMAP2: u64 = 192;

const GENERIC_NR_BRK: u64 = 214;
const GENERIC_NR_MUNMAP: u64 = 215;
const GENERIC_NR_MMAP: u64 = 222;

const MIPS32_NR_BRK: u64 = 4_045;
const MIPS32_NR_MMAP: u64 = 4_090;
const MIPS32_NR_MUNMAP: u64 = 4_091;
const MIPS32_NR_MMAP2: u64 = 4_210;

const MIPS64_NR_MMAP: u64 = 5_009;
const MIPS64_NR_MUNMAP: u64 = 5_011;
const MIPS64_NR_BRK: u64 = 5_012;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CalleeRole {
    BrkOrMmap,
    Munmap,
    Memset,
    Other,
}

fn classify_callee_name(raw: &str) -> CalleeRole {
    let trimmed = raw
        .trim_start_matches('_')
        .split('@')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match trimmed.as_str() {
        "brk" | "sbrk" | "mmap" | "mmap64" => CalleeRole::BrkOrMmap,
        "munmap" => CalleeRole::Munmap,
        "memset" | "bzero" => CalleeRole::Memset,
        _ => CalleeRole::Other,
    }
}

/// Inspect a `PcodeOp::CallOther` instruction and return the effective Linux syscall ABI [`ArchId`]
/// iff it is a genuine syscall trap (filtering out non-syscall interrupts like x86 `INT3` vector 3
/// and routing `x86_64` `int 0x80` to 32-bit `ArchId::X86` syscall numbers).
fn syscall_abi_arch_for_callother(info: &IsaInfo, op: &PcodeInst) -> Option<ArchId> {
    let id_vn = op.inputs.first()?;
    let Ok(raw_id) = u32::try_from(id_vn.offset) else {
        return None;
    };
    let uop_name = info.user_op_name(UserOpId(raw_id))?;
    let lower = uop_name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "syscall" | "sysenter" | "ecall" | "svc" | "callsupervisor" => Some(info.arch),
        "swi" | "int" | "softwareinterrupt" => {
            let vec_vn = op.inputs.get(1)?;
            if vec_vn.space != info.const_space {
                return None;
            }
            match info.arch {
                ArchId::X86 | ArchId::X86_64 if vec_vn.offset == X86_LINUX_SYSCALL_VECTOR => {
                    Some(ArchId::X86)
                }
                ArchId::Arm | ArchId::Thumb if vec_vn.offset == ARM_LINUX_SYSCALL_VECTOR => {
                    Some(info.arch)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn syscall_reg_offsets(info: &IsaInfo) -> BTreeSet<u64> {
    let names: &[&str] = match info.arch {
        ArchId::X86_64 => &["RAX", "EAX", "AX", "AL"],
        ArchId::X86 => &["EAX", "AX", "AL"],
        ArchId::Aarch64 => &["x8", "w8"],
        ArchId::Arm | ArchId::Thumb => &["r7"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["a7", "x17"],
        ArchId::Mips32 | ArchId::Mips64 => &["v0", "r2"],
        ArchId::Custom(_) => &[],
    };
    collect_reg_offsets(info, names)
}

fn abi_return_reg_offsets(info: &IsaInfo) -> BTreeSet<u64> {
    let names: &[&str] = match info.arch {
        ArchId::X86_64 => &["RAX", "EAX", "AX", "AL"],
        ArchId::X86 => &["EAX", "AX", "AL"],
        ArchId::Aarch64 => &["x0", "w0"],
        ArchId::Arm | ArchId::Thumb => &["r0"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["a0", "x10"],
        ArchId::Mips32 | ArchId::Mips64 => &["v0", "r2"],
        ArchId::Custom(_) => &["r0", "ret", "a0"],
    };
    collect_reg_offsets(info, names)
}

fn collect_reg_offsets(info: &IsaInfo, names: &[&str]) -> BTreeSet<u64> {
    let mut offsets = BTreeSet::new();
    for name in names {
        if let Some(vn) = info.registers.varnode_by_name(name)
            && vn.space == info.register_space
        {
            let _ins = offsets.insert(vn.offset);
        }
    }
    offsets
}

fn classify_abi_syscall_nr(arch: ArchId, nr: u64) -> CalleeRole {
    match arch {
        ArchId::X86_64 => match nr {
            X86_64_NR_BRK | X86_64_NR_MMAP => CalleeRole::BrkOrMmap,
            X86_64_NR_MUNMAP => CalleeRole::Munmap,
            _ => CalleeRole::Other,
        },
        ArchId::X86 | ArchId::Arm | ArchId::Thumb => match nr {
            X86_NR_BRK | X86_NR_MMAP | X86_NR_MMAP2 => CalleeRole::BrkOrMmap,
            X86_NR_MUNMAP => CalleeRole::Munmap,
            _ => CalleeRole::Other,
        },
        ArchId::Aarch64 | ArchId::Riscv64 | ArchId::Riscv32 => match nr {
            GENERIC_NR_BRK | GENERIC_NR_MMAP => CalleeRole::BrkOrMmap,
            GENERIC_NR_MUNMAP => CalleeRole::Munmap,
            _ => CalleeRole::Other,
        },
        ArchId::Mips32 => match nr {
            MIPS32_NR_BRK | MIPS32_NR_MMAP | MIPS32_NR_MMAP2 => CalleeRole::BrkOrMmap,
            MIPS32_NR_MUNMAP => CalleeRole::Munmap,
            _ => CalleeRole::Other,
        },
        ArchId::Mips64 => match nr {
            MIPS64_NR_BRK | MIPS64_NR_MMAP => CalleeRole::BrkOrMmap,
            MIPS64_NR_MUNMAP => CalleeRole::Munmap,
            _ => CalleeRole::Other,
        },
        ArchId::Custom(_) => CalleeRole::Other,
    }
}

/// Scan functions in `view` for stripped allocator candidates using both direct libc call targets
/// (`brk`/`mmap`/`munmap`/`memset`) and raw `PcodeOp::CallOther` Linux ABI syscalls.
pub(crate) fn collect_stripped_alloc_hints(
    view: &ProgramView,
    isa: &Arc<CompiledIsa>,
    lift_cache: &Arc<dyn LiftCache>,
    space: AddressSpaceId,
    existing: &BTreeSet<u64>,
) -> Vec<StrippedFnHint> {
    let info = isa.info();
    let const_space = info.const_space;
    let reg_space = info.register_space;
    let unique_space = info.unique_space;
    let syscall_regs = syscall_reg_offsets(info);
    let return_regs = abi_return_reg_offsets(info);
    let mut brk_addrs = BTreeSet::new();
    let mut munmap_addrs = BTreeSet::new();
    let mut memset_addrs = BTreeSet::new();
    for sym in view.symbols() {
        match classify_callee_name(&sym.name) {
            CalleeRole::BrkOrMmap => {
                let _ins = brk_addrs.insert(sym.addr.offset);
            }
            CalleeRole::Munmap => {
                let _ins = munmap_addrs.insert(sym.addr.offset);
            }
            CalleeRole::Memset => {
                let _ins = memset_addrs.insert(sym.addr.offset);
            }
            CalleeRole::Other => {}
        }
    }
    for func in view.functions() {
        match classify_callee_name(&func.name) {
            CalleeRole::BrkOrMmap => {
                let _ins = brk_addrs.insert(func.entry.offset);
            }
            CalleeRole::Munmap => {
                let _ins = munmap_addrs.insert(func.entry.offset);
            }
            CalleeRole::Memset => {
                let _ins = memset_addrs.insert(func.entry.offset);
            }
            CalleeRole::Other => {}
        }
    }

    let lifter = Lifter::from_compiled_isa_arc(Arc::clone(isa), Arc::clone(lift_cache));
    let mut hints = Vec::new();
    for func in view.functions().take(MAX_DEEP_ALLOC_SCAN_FUNCS) {
        if func.entry.space != space || existing.contains(&func.entry.offset) {
            continue;
        }
        let is_exec = view
            .segment_at(func.entry)
            .is_some_and(|s| s.perms.contains(Perms::EXECUTE));
        if !is_exec {
            continue;
        }
        let Ok(lifted) = lift_function(&lifter, view, func.entry, None) else {
            continue;
        };
        let mut calls_brk_or_mmap = false;
        let mut calls_munmap = false;
        let mut zeroes_result = false;
        let mut multiplies_first_two_args = false;
        let mut saw_add_15 = false;
        let mut saw_and_not_15 = false;
        let mut null_guard_arg0 = false;
        let mut reads_negative_header = false;
        let mut wrote_return_reg = false;
        let mut read_before_write: BTreeSet<u64> = BTreeSet::new();
        let mut written_regs: BTreeSet<u64> = BTreeSet::new();
        let mut byte_len = 0u32;

        for blk in lifted.blocks.values().take(MAX_DEEP_ALLOC_SCAN_BLOCKS) {
            byte_len = byte_len.saturating_add(u32::try_from(blk.range.len()).unwrap_or(u32::MAX));
            let mut last_syscall_const: Option<u64> = None;
            let mut unique_consts: BTreeMap<u64, u64> = BTreeMap::new();
            for li in &blk.insts {
                for op in &li.decoded.ops {
                    for inp in &op.inputs {
                        if inp.space == reg_space && !written_regs.contains(&inp.offset) {
                            let _ins = read_before_write.insert(inp.offset);
                        }
                    }
                    if let Some(out) = op.output {
                        let resolved_const = match op.op {
                            PcodeOp::Copy | PcodeOp::IntZExt | PcodeOp::IntSExt => {
                                op.inputs.first().and_then(|v| {
                                    if v.space == const_space {
                                        Some(v.offset)
                                    } else if v.space == unique_space {
                                        unique_consts.get(&v.offset).copied()
                                    } else {
                                        None
                                    }
                                })
                            }
                            PcodeOp::IntAdd | PcodeOp::IntOr => {
                                if op.inputs.len() == 2 {
                                    let a = op.inputs[0];
                                    let b = op.inputs[1];
                                    let av = if a.space == const_space {
                                        Some(a.offset)
                                    } else if a.space == unique_space {
                                        unique_consts.get(&a.offset).copied()
                                    } else {
                                        None
                                    };
                                    let bv = if b.space == const_space {
                                        Some(b.offset)
                                    } else if b.space == unique_space {
                                        unique_consts.get(&b.offset).copied()
                                    } else {
                                        None
                                    };
                                    match (av, bv) {
                                        (Some(x), Some(y)) => Some(if op.op == PcodeOp::IntAdd {
                                            x.wrapping_add(y)
                                        } else {
                                            x | y
                                        }),
                                        _ => None,
                                    }
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if out.space == unique_space {
                            if let Some(val) = resolved_const {
                                let _prev = unique_consts.insert(out.offset, val);
                            } else {
                                let _rem = unique_consts.remove(&out.offset);
                            }
                        } else if out.space == reg_space && syscall_regs.contains(&out.offset) {
                            last_syscall_const = resolved_const;
                        }
                    }

                    match op.op {
                        PcodeOp::Call => {
                            if let Some(target) = op.inputs.first() {
                                if brk_addrs.contains(&target.offset) {
                                    calls_brk_or_mmap = true;
                                }
                                if munmap_addrs.contains(&target.offset) {
                                    calls_munmap = true;
                                }
                                if memset_addrs.contains(&target.offset) {
                                    zeroes_result = true;
                                }
                            }
                        }
                        PcodeOp::CallOther => {
                            if let Some(abi_arch) = syscall_abi_arch_for_callother(info, op)
                                && let Some(nr) = last_syscall_const
                            {
                                match classify_abi_syscall_nr(abi_arch, nr) {
                                    CalleeRole::BrkOrMmap => calls_brk_or_mmap = true,
                                    CalleeRole::Munmap => calls_munmap = true,
                                    CalleeRole::Memset | CalleeRole::Other => {}
                                }
                            }
                        }
                        PcodeOp::IntMult => {
                            multiplies_first_two_args = true;
                        }
                        PcodeOp::IntAdd => {
                            if op
                                .inputs
                                .iter()
                                .any(|v| v.space == const_space && v.offset == ALIGN_ADD_15)
                            {
                                saw_add_15 = true;
                            }
                        }
                        PcodeOp::IntAnd => {
                            if op.inputs.iter().any(|v| {
                                v.space == const_space
                                    && v.offset != 0
                                    && (v.offset & ALIGN_MASK_LOW_4) == 0
                                    && v.offset.count_ones() >= 4
                            }) {
                                saw_and_not_15 = true;
                            }
                        }
                        PcodeOp::IntSub => {
                            if op.inputs.get(1).is_some_and(|v| {
                                v.space == const_space
                                    && (v.offset == HEADER_SUB_8 || v.offset == HEADER_SUB_16)
                            }) {
                                reads_negative_header = true;
                            }
                        }
                        PcodeOp::IntEqual | PcodeOp::IntNotEqual
                            if op
                                .inputs
                                .iter()
                                .any(|v| v.space == const_space && v.offset == 0) =>
                        {
                            null_guard_arg0 = true;
                        }
                        _ => {}
                    }
                    if let Some(out) = op.output
                        && out.space == reg_space
                    {
                        if return_regs.contains(&out.offset) {
                            wrote_return_reg = true;
                        }
                        let _ins = written_regs.insert(out.offset);
                    }
                }
            }
        }
        let arg_count = u8::try_from(read_before_write.len().min(6)).unwrap_or(6);
        let aligns_size_16 = saw_add_15 && saw_and_not_15;
        let returns_value = wrote_return_reg && !calls_munmap;
        if (calls_brk_or_mmap && aligns_size_16)
            || (multiplies_first_two_args && zeroes_result)
            || (calls_munmap && null_guard_arg0)
            || (null_guard_arg0 && reads_negative_header && !returns_value)
        {
            hints.push(StrippedFnHint {
                addr: func.entry.offset,
                byte_len,
                arg_count,
                calls_brk_or_mmap,
                calls_munmap,
                multiplies_first_two_args,
                zeroes_result,
                aligns_size_16,
                null_guard_arg0,
                reads_negative_header,
                returns_value,
            });
        }
    }
    hints
}
