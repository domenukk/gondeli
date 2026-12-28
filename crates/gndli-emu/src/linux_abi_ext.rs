//! Extra Linux user-mode syscall ABIs: i386 (`int 0x80`), MIPS O32, MIPS N64, PowerPC64 and
//! LoongArch64.
//!
//! Every table here was cross-checked against the kernel UAPI headers
//! (`asm/unistd_32.h`, `asm/unistd_o32.h`, `asm/unistd_n64.h`, `asm/unistd_64.h`) and every
//! register name against the Ghidra 12.2 SLEIGH sources:
//!
//! * x86 (`ia.sinc`): 32-bit GPRs are upper-case `EAX`..`EDI`, stack pointer `ESP`.
//! * MIPS (`mips.sinc`): Ghidra always uses the O32 register spelling, also for MIPS64, so the
//!   N64 argument registers `$8`..`$11` (kernel/N64 names `a4`..`a7`) are named `t0`..`t3`.
//!   `a4`..`a7` are kept as secondary candidates for SLEIGH variants that spell them N64-style.
//! * PowerPC (`ppc_common.sinc`): GPRs `r0`..`r31`, stack pointer `r1`; the condition register
//!   is split into eight 1-byte registers `cr0`..`cr7` (see [`PPC_CR0_SO_MASK`]).
//! * LoongArch (`loongarch_main.sinc`): ABI names `a0`..`a7`, stack pointer `sp`.
//!
//! ABI quirks callers must handle when wiring these tables into a syscall handler:
//!
//! * MIPS O32 passes syscall arguments 5 and 6 on the user stack at
//!   [`ExtLinuxAbi::o32_stack_arg_offset`] (`sp+16`, `sp+20`); those slots have empty register
//!   candidate lists in [`ExtAbiRegs::args`].
//! * MIPS `pipe` returns the two descriptors in `v0`/`v1` instead of through a user pointer.
//! * i386 `old_mmap` (#90, `SysOp::OldMmap`) takes one pointer to six 32-bit words.
//! * i386, MIPS and PowerPC use `CLONE_BACKWARDS` (`flags, newsp, ptid, tls, ctid`), while
//!   LoongArch64 uses the asm-generic order (`flags, newsp, ptid, ctid, tls`).
//! * MIPS and PowerPC report failure out of band ([`SyscallErrorConvention`]), see
//!   [`encode_syscall_result`].

#![forbid(unsafe_code)]

use gndli_core::ArchId;
use gndli_sleigh::IsaInfo;

use crate::linux_user::SysOp;

/// First syscall number of the MIPS O32 ABI (`__NR_Linux` for O32).
const MIPS_O32_SYSCALL_BASE: u64 = 4000;
/// First syscall number of the MIPS N64 ABI (`__NR_Linux` for N64).
const MIPS_N64_SYSCALL_BASE: u64 = 5000;
/// Byte offset from `sp` of O32 syscall argument 5 (argument 6 follows 4 bytes later).
const MIPS_O32_STACK_ARG_OFFSET: u64 = 16;
/// Largest errno the kernel returns as a negated value (`MAX_ERRNO`).
const MAX_ERRNO: i64 = 4095;

/// `EM_386` from the ELF specification.
const EM_386: u16 = 3;
/// `EM_MIPS` from the ELF specification (shared by O32 and N64).
const EM_MIPS: u16 = 8;
/// `EM_PPC64` from the ELF specification.
const EM_PPC64: u16 = 21;
/// `EM_LOONGARCH` from the ELF specification.
const EM_LOONGARCH: u16 = 258;

/// Value written to the MIPS `a3` register when a syscall fails.
pub const MIPS_A3_ERROR: u64 = 1;

/// Mask of the summary-overflow (SO) bit inside Ghidra's 1-byte `cr0` register.
///
/// Ghidra models each 4-bit CR field as its own 1-byte register holding the field in the low
/// nibble with the architectural bit order `LT GT EQ SO` = `0b1000 0b0100 0b0010 0b0001`
/// (`setCrBit(cr, i, b)` shifts by `3 - i`; `cr0flags` puts `xer_so` at bit index 3). The
/// kernel signals a failed `sc` by setting CR0.SO, so the flag value to write is `0x1`.
/// Writing the full [`ExtSyscallResult::err_flag`] value also clears LT/GT/EQ, which the
/// syscall ABI leaves undefined.
pub const PPC_CR0_SO_MASK: u64 = 0b0001;

/// Language-id prefix of Ghidra's PowerPC languages (matched case-insensitively).
const PPC_LANGUAGE_PREFIX: &str = "PowerPC:";
/// Language-id prefix of Ghidra's LoongArch languages (matched case-insensitively).
const LOONGARCH_LANGUAGE_PREFIX: &str = "Loongarch:";
/// Address width that selects the 64-bit PowerPC / LoongArch ABIs.
const ADDR_BITS_64: u32 = 64;

/// Linux user-mode syscall ABI not covered by the base (`x86_64`/`aarch64`/`arm`/`riscv`) table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtLinuxAbi {
    /// 32-bit x86 using `int 0x80` (`syscall_32.tbl`).
    I386,
    /// MIPS O32 (`syscall_o32.tbl`, numbers start at 4000).
    MipsO32,
    /// MIPS N64 (`syscall_n64.tbl`, numbers start at 5000).
    MipsN64,
    /// 64-bit PowerPC, both endiannesses (`syscall.tbl`, 64-bit subset).
    Ppc64,
    /// LoongArch64 (asm-generic `unistd.h`).
    LoongArch64,
}

/// How a syscall reports failure to user space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyscallErrorConvention {
    /// The return register holds `-errno` on failure (x86, LoongArch, Arm, RISC-V).
    NegatedReturn,
    /// MIPS: `v0` holds the positive errno and `a3` is set to 1 on failure, 0 on success.
    MipsA3Flag,
    /// PowerPC: `r3` holds the positive errno and CR0.SO is set on failure, clear on success.
    PpcCr0So,
}

/// Candidate SLEIGH register names (first resolvable name wins) for each ABI slot.
#[derive(Clone, Copy, Debug)]
pub struct ExtAbiRegs {
    /// Register holding the syscall number.
    pub num: &'static [&'static str],
    /// Registers holding arguments 1..=6; an empty slot means the argument lives on the
    /// stack (see [`ExtLinuxAbi::o32_stack_arg_offset`]).
    pub args: [&'static [&'static str]; 6],
    /// Register receiving the primary return value.
    pub ret: &'static [&'static str],
    /// Register receiving the out-of-band error flag, if the ABI has one.
    pub err_flag: Option<&'static [&'static str]>,
}

/// Syscall result split into the values to write back per [`SyscallErrorConvention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtSyscallResult {
    /// Value for the primary return register.
    pub value: u64,
    /// Value for [`ExtAbiRegs::err_flag`], `None` for [`SyscallErrorConvention::NegatedReturn`].
    pub err_flag: Option<u64>,
}

const I386_REGS: ExtAbiRegs = ExtAbiRegs {
    num: &["EAX"],
    args: [&["EBX"], &["ECX"], &["EDX"], &["ESI"], &["EDI"], &["EBP"]],
    ret: &["EAX"],
    err_flag: None,
};

const MIPS_O32_REGS: ExtAbiRegs = ExtAbiRegs {
    num: &["v0"],
    args: [&["a0"], &["a1"], &["a2"], &["a3"], &[], &[]],
    ret: &["v0"],
    err_flag: Some(&["a3"]),
};

const MIPS_N64_REGS: ExtAbiRegs = ExtAbiRegs {
    num: &["v0"],
    args: [
        &["a0"],
        &["a1"],
        &["a2"],
        &["a3"],
        &["t0", "a4"],
        &["t1", "a5"],
    ],
    ret: &["v0"],
    err_flag: Some(&["a3"]),
};

const PPC64_REGS: ExtAbiRegs = ExtAbiRegs {
    num: &["r0"],
    args: [&["r3"], &["r4"], &["r5"], &["r6"], &["r7"], &["r8"]],
    ret: &["r3"],
    err_flag: Some(&["cr0"]),
};

const LOONGARCH64_REGS: ExtAbiRegs = ExtAbiRegs {
    num: &["a7"],
    args: [&["a0"], &["a1"], &["a2"], &["a3"], &["a4"], &["a5"]],
    ret: &["a0"],
    err_flag: None,
};

/// Case-insensitive ASCII prefix test.
fn starts_with_ignore_case(s: &str, prefix: &str) -> bool {
    s.get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

impl ExtLinuxAbi {
    /// Detect the extended ABI for `isa`, or `None` when the base table (or nothing) applies.
    #[must_use]
    pub fn detect(isa: &IsaInfo) -> Option<Self> {
        match isa.arch {
            ArchId::X86 => return Some(Self::I386),
            ArchId::Mips32 => return Some(Self::MipsO32),
            // N64 only: Ghidra `64-32addr` (N32) languages have 32-bit addresses and use the
            // unsupported 6000-based N32 table, so they fail closed instead of misdecoding.
            ArchId::Mips64 if isa.addr_bits == ADDR_BITS_64 => return Some(Self::MipsN64),
            ArchId::Mips64 => return None,
            _ => {}
        }
        if isa.addr_bits != ADDR_BITS_64 {
            return None;
        }
        if starts_with_ignore_case(&isa.language_id, PPC_LANGUAGE_PREFIX) {
            Some(Self::Ppc64)
        } else if starts_with_ignore_case(&isa.language_id, LOONGARCH_LANGUAGE_PREFIX) {
            Some(Self::LoongArch64)
        } else {
            None
        }
    }

    /// Candidate register names for the syscall number, arguments, return and error flag.
    #[must_use]
    pub const fn regs(self) -> ExtAbiRegs {
        match self {
            Self::I386 => I386_REGS,
            Self::MipsO32 => MIPS_O32_REGS,
            Self::MipsN64 => MIPS_N64_REGS,
            Self::Ppc64 => PPC64_REGS,
            Self::LoongArch64 => LOONGARCH64_REGS,
        }
    }

    /// Offset from the stack pointer of syscall argument 5 for ABIs that pass it on the stack
    /// (argument 6 follows one 32-bit word later).
    #[must_use]
    pub const fn o32_stack_arg_offset(self) -> Option<u64> {
        match self {
            Self::MipsO32 => Some(MIPS_O32_STACK_ARG_OFFSET),
            Self::I386 | Self::MipsN64 | Self::Ppc64 | Self::LoongArch64 => None,
        }
    }

    /// Candidate SLEIGH names of the stack pointer register.
    #[must_use]
    pub const fn stack_pointer_names(self) -> &'static [&'static str] {
        match self {
            Self::I386 => &["ESP"],
            Self::MipsO32 | Self::MipsN64 | Self::LoongArch64 => &["sp"],
            Self::Ppc64 => &["r1"],
        }
    }

    /// How this ABI reports syscall failure.
    #[must_use]
    pub const fn error_convention(self) -> SyscallErrorConvention {
        match self {
            Self::I386 | Self::LoongArch64 => SyscallErrorConvention::NegatedReturn,
            Self::MipsO32 | Self::MipsN64 => SyscallErrorConvention::MipsA3Flag,
            Self::Ppc64 => SyscallErrorConvention::PpcCr0So,
        }
    }

    /// `uname -m` machine string a native kernel reports for this ABI.
    #[must_use]
    pub const fn uname_machine(self, big_endian: bool) -> &'static str {
        match self {
            Self::I386 => "i686",
            Self::MipsO32 => "mips",
            Self::MipsN64 => "mips64",
            Self::Ppc64 => {
                if big_endian {
                    "ppc64"
                } else {
                    "ppc64le"
                }
            }
            Self::LoongArch64 => "loongarch64",
        }
    }

    /// ELF `e_machine` value of executables for this ABI.
    #[must_use]
    pub const fn elf_machine(self) -> u16 {
        match self {
            Self::I386 => EM_386,
            Self::MipsO32 | Self::MipsN64 => EM_MIPS,
            Self::Ppc64 => EM_PPC64,
            Self::LoongArch64 => EM_LOONGARCH,
        }
    }

    /// Normalize a raw syscall number of this ABI into a [`SysOp`].
    ///
    /// Time64 / `*32` / `*64` aliases map to the same [`SysOp`] as the base call, matching
    /// the conventions of `linux_user_helpers::decode_syscall_num` (e.g. `clock_nanosleep`
    /// maps to [`SysOp::Nanosleep`] and `epoll_pwait` to [`SysOp::EpollWait`]).
    #[must_use]
    pub(crate) const fn decode(self, num: u64) -> SysOp {
        match self {
            Self::I386 => decode_i386(num),
            Self::MipsO32 => decode_mips_o32(num.wrapping_sub(MIPS_O32_SYSCALL_BASE)),
            Self::MipsN64 => decode_mips_n64(num.wrapping_sub(MIPS_N64_SYSCALL_BASE)),
            Self::Ppc64 => decode_ppc64(num),
            Self::LoongArch64 => decode_loongarch64(num),
        }
    }
}

/// i386 `int 0x80` table (`arch/x86/entry/syscalls/syscall_32.tbl`).
const fn decode_i386(num: u64) -> SysOp {
    match num {
        1 => SysOp::Exit,
        2 => SysOp::Fork,
        3 => SysOp::Read,
        4 => SysOp::Write,
        5 => SysOp::Open,
        6 => SysOp::Close,
        11 => SysOp::Execve,
        19 => SysOp::Lseek,
        20 => SysOp::Getpid,
        24 | 199 => SysOp::Getuid,
        33 => SysOp::Access,
        41 => SysOp::Dup,
        42 => SysOp::Pipe,
        45 => SysOp::Brk,
        47 | 200 => SysOp::Getgid,
        49 | 201 => SysOp::Geteuid,
        50 | 202 => SysOp::Getegid,
        54 => SysOp::Ioctl,
        55 | 221 => SysOp::Fcntl,
        64 => SysOp::Getppid,
        85 => SysOp::Readlink,
        90 => SysOp::OldMmap,
        91 => SysOp::Munmap,
        106 => SysOp::Stat,
        107 => SysOp::Lstat,
        108 => SysOp::Fstat,
        114 => SysOp::Wait4,
        120 => SysOp::Clone,
        122 => SysOp::Uname,
        125 => SysOp::Mprotect,
        140 => SysOp::Llseek,
        146 => SysOp::Writev,
        158 => SysOp::SchedYield,
        162 | 267 | 407 => SysOp::Nanosleep,
        168 => SysOp::Poll,
        172 => SysOp::Prctl,
        173 => SysOp::RtSigreturn,
        174 => SysOp::RtSigaction,
        175 => SysOp::RtSigprocmask,
        180 => SysOp::Pread64,
        183 => SysOp::Getcwd,
        186 => SysOp::Sigaltstack,
        190 => SysOp::Vfork,
        191 => SysOp::Ugetrlimit,
        192 => SysOp::Mmap2,
        195 => SysOp::Stat64,
        196 => SysOp::Lstat64,
        197 => SysOp::Fstat64,
        219 => SysOp::Madvise,
        220 => SysOp::Getdents64,
        224 => SysOp::Gettid,
        240 | 422 => SysOp::Futex,
        242 => SysOp::SchedGetaffinity,
        243 => SysOp::SetThreadArea,
        252 => SysOp::ExitGroup,
        255 => SysOp::EpollCtl,
        256 | 319 => SysOp::EpollWait,
        258 => SysOp::SetTidAddress,
        265 => SysOp::ClockGettime,
        270 => SysOp::Tgkill,
        295 => SysOp::Openat,
        300 => SysOp::Fstatat64,
        305 => SysOp::Readlinkat,
        307 => SysOp::Faccessat,
        309 => SysOp::Ppoll,
        311 => SysOp::SetRobustList,
        329 => SysOp::EpollCreate1,
        330 => SysOp::Dup3,
        331 => SysOp::Pipe2,
        340 => SysOp::Prlimit64,
        355 => SysOp::Getrandom,
        383 => SysOp::Statx,
        384 => SysOp::ArchPrctl,
        386 => SysOp::Rseq,
        403 => SysOp::ClockGettime64,
        439 => SysOp::Faccessat2,
        _ => SysOp::Unknown,
    }
}

/// MIPS O32 table (`arch/mips/kernel/syscalls/syscall_o32.tbl`), indexed by `num - 4000`.
///
/// O32 `getrlimit` (#76) is the full-range variant, so it maps to [`SysOp::Ugetrlimit`];
/// O32 `mmap` (#90) is `sys_mips_mmap` with six ordinary arguments, i.e. [`SysOp::Mmap`].
const fn decode_mips_o32(n: u64) -> SysOp {
    match n {
        1 => SysOp::Exit,
        2 => SysOp::Fork,
        3 => SysOp::Read,
        4 => SysOp::Write,
        5 => SysOp::Open,
        6 => SysOp::Close,
        11 => SysOp::Execve,
        19 => SysOp::Lseek,
        20 => SysOp::Getpid,
        24 => SysOp::Getuid,
        33 => SysOp::Access,
        41 => SysOp::Dup,
        42 => SysOp::Pipe,
        45 => SysOp::Brk,
        47 => SysOp::Getgid,
        49 => SysOp::Geteuid,
        50 => SysOp::Getegid,
        54 => SysOp::Ioctl,
        55 | 220 => SysOp::Fcntl,
        64 => SysOp::Getppid,
        76 => SysOp::Ugetrlimit,
        85 => SysOp::Readlink,
        90 => SysOp::Mmap,
        91 => SysOp::Munmap,
        106 => SysOp::Stat,
        107 => SysOp::Lstat,
        108 => SysOp::Fstat,
        114 => SysOp::Wait4,
        120 => SysOp::Clone,
        122 => SysOp::Uname,
        125 => SysOp::Mprotect,
        140 => SysOp::Llseek,
        146 => SysOp::Writev,
        147 => SysOp::Cacheflush,
        162 => SysOp::SchedYield,
        166 | 265 | 407 => SysOp::Nanosleep,
        188 => SysOp::Poll,
        192 => SysOp::Prctl,
        193 => SysOp::RtSigreturn,
        194 => SysOp::RtSigaction,
        195 => SysOp::RtSigprocmask,
        200 => SysOp::Pread64,
        203 => SysOp::Getcwd,
        206 => SysOp::Sigaltstack,
        210 => SysOp::Mmap2,
        213 => SysOp::Stat64,
        214 => SysOp::Lstat64,
        215 => SysOp::Fstat64,
        218 => SysOp::Madvise,
        219 => SysOp::Getdents64,
        222 => SysOp::Gettid,
        238 | 422 => SysOp::Futex,
        240 => SysOp::SchedGetaffinity,
        246 => SysOp::ExitGroup,
        249 => SysOp::EpollCtl,
        250 | 313 => SysOp::EpollWait,
        252 => SysOp::SetTidAddress,
        263 => SysOp::ClockGettime,
        266 => SysOp::Tgkill,
        283 => SysOp::SetThreadArea,
        288 => SysOp::Openat,
        293 => SysOp::Fstatat64,
        298 => SysOp::Readlinkat,
        300 => SysOp::Faccessat,
        302 => SysOp::Ppoll,
        309 => SysOp::SetRobustList,
        326 => SysOp::EpollCreate1,
        327 => SysOp::Dup3,
        328 => SysOp::Pipe2,
        338 => SysOp::Prlimit64,
        353 => SysOp::Getrandom,
        366 => SysOp::Statx,
        367 => SysOp::Rseq,
        403 => SysOp::ClockGettime64,
        439 => SysOp::Faccessat2,
        _ => SysOp::Unknown,
    }
}

/// MIPS N64 table (`arch/mips/kernel/syscalls/syscall_n64.tbl`), indexed by `num - 5000`.
///
/// N64 `getrlimit` (#95) is the full-range variant, so it maps to [`SysOp::Ugetrlimit`].
const fn decode_mips_n64(n: u64) -> SysOp {
    match n {
        0 => SysOp::Read,
        1 => SysOp::Write,
        2 => SysOp::Open,
        3 => SysOp::Close,
        4 => SysOp::Stat,
        5 => SysOp::Fstat,
        6 => SysOp::Lstat,
        7 => SysOp::Poll,
        8 => SysOp::Lseek,
        9 => SysOp::Mmap,
        10 => SysOp::Mprotect,
        11 => SysOp::Munmap,
        12 => SysOp::Brk,
        13 => SysOp::RtSigaction,
        14 => SysOp::RtSigprocmask,
        15 => SysOp::Ioctl,
        16 => SysOp::Pread64,
        19 => SysOp::Writev,
        20 => SysOp::Access,
        21 => SysOp::Pipe,
        23 => SysOp::SchedYield,
        27 => SysOp::Madvise,
        31 => SysOp::Dup,
        34 | 224 => SysOp::Nanosleep,
        38 => SysOp::Getpid,
        55 => SysOp::Clone,
        56 => SysOp::Fork,
        57 => SysOp::Execve,
        58 => SysOp::Exit,
        59 => SysOp::Wait4,
        61 => SysOp::Uname,
        70 => SysOp::Fcntl,
        77 => SysOp::Getcwd,
        87 => SysOp::Readlink,
        95 => SysOp::Ugetrlimit,
        100 => SysOp::Getuid,
        102 => SysOp::Getgid,
        105 => SysOp::Geteuid,
        106 => SysOp::Getegid,
        108 => SysOp::Getppid,
        129 => SysOp::Sigaltstack,
        153 => SysOp::Prctl,
        178 => SysOp::Gettid,
        194 => SysOp::Futex,
        196 => SysOp::SchedGetaffinity,
        197 => SysOp::Cacheflush,
        205 => SysOp::ExitGroup,
        208 => SysOp::EpollCtl,
        209 | 272 => SysOp::EpollWait,
        211 => SysOp::RtSigreturn,
        212 => SysOp::SetTidAddress,
        222 => SysOp::ClockGettime,
        225 => SysOp::Tgkill,
        242 => SysOp::SetThreadArea,
        247 => SysOp::Openat,
        252 => SysOp::Newfstatat,
        257 => SysOp::Readlinkat,
        259 => SysOp::Faccessat,
        261 => SysOp::Ppoll,
        268 => SysOp::SetRobustList,
        285 => SysOp::EpollCreate1,
        286 => SysOp::Dup3,
        287 => SysOp::Pipe2,
        297 => SysOp::Prlimit64,
        308 => SysOp::Getdents64,
        313 => SysOp::Getrandom,
        326 => SysOp::Statx,
        327 => SysOp::Rseq,
        439 => SysOp::Faccessat2,
        _ => SysOp::Unknown,
    }
}

/// PowerPC64 table (`arch/powerpc/kernel/syscalls/syscall.tbl`, `common`/`64` entries).
const fn decode_ppc64(num: u64) -> SysOp {
    match num {
        1 => SysOp::Exit,
        2 => SysOp::Fork,
        3 => SysOp::Read,
        4 => SysOp::Write,
        5 => SysOp::Open,
        6 => SysOp::Close,
        11 => SysOp::Execve,
        19 => SysOp::Lseek,
        20 => SysOp::Getpid,
        24 => SysOp::Getuid,
        33 => SysOp::Access,
        41 => SysOp::Dup,
        42 => SysOp::Pipe,
        45 => SysOp::Brk,
        47 => SysOp::Getgid,
        49 => SysOp::Geteuid,
        50 => SysOp::Getegid,
        54 => SysOp::Ioctl,
        55 => SysOp::Fcntl,
        64 => SysOp::Getppid,
        85 => SysOp::Readlink,
        90 => SysOp::Mmap,
        91 => SysOp::Munmap,
        106 => SysOp::Stat,
        107 => SysOp::Lstat,
        108 => SysOp::Fstat,
        114 => SysOp::Wait4,
        120 => SysOp::Clone,
        122 => SysOp::Uname,
        125 => SysOp::Mprotect,
        140 => SysOp::Llseek,
        146 => SysOp::Writev,
        158 => SysOp::SchedYield,
        162 | 248 => SysOp::Nanosleep,
        167 => SysOp::Poll,
        171 => SysOp::Prctl,
        172 => SysOp::RtSigreturn,
        173 => SysOp::RtSigaction,
        174 => SysOp::RtSigprocmask,
        179 => SysOp::Pread64,
        182 => SysOp::Getcwd,
        185 => SysOp::Sigaltstack,
        189 => SysOp::Vfork,
        190 => SysOp::Ugetrlimit,
        202 => SysOp::Getdents64,
        205 => SysOp::Madvise,
        207 => SysOp::Gettid,
        221 => SysOp::Futex,
        223 => SysOp::SchedGetaffinity,
        232 => SysOp::SetTidAddress,
        234 => SysOp::ExitGroup,
        237 => SysOp::EpollCtl,
        238 | 303 => SysOp::EpollWait,
        246 => SysOp::ClockGettime,
        250 => SysOp::Tgkill,
        286 => SysOp::Openat,
        291 => SysOp::Newfstatat,
        296 => SysOp::Readlinkat,
        298 => SysOp::Faccessat,
        300 => SysOp::SetRobustList,
        315 => SysOp::EpollCreate1,
        316 => SysOp::Dup3,
        317 => SysOp::Pipe2,
        325 => SysOp::Prlimit64,
        359 => SysOp::Getrandom,
        383 => SysOp::Statx,
        387 => SysOp::Rseq,
        439 => SysOp::Faccessat2,
        _ => SysOp::Unknown,
    }
}

/// LoongArch64 table (asm-generic `unistd.h`; `fstat`/`newfstatat` exist since Linux 6.11).
const fn decode_loongarch64(num: u64) -> SysOp {
    match num {
        17 => SysOp::Getcwd,
        20 => SysOp::EpollCreate1,
        21 => SysOp::EpollCtl,
        22 => SysOp::EpollWait,
        23 => SysOp::Dup,
        24 => SysOp::Dup3,
        25 => SysOp::Fcntl,
        29 => SysOp::Ioctl,
        48 => SysOp::Faccessat,
        56 => SysOp::Openat,
        57 => SysOp::Close,
        59 => SysOp::Pipe2,
        61 => SysOp::Getdents64,
        62 => SysOp::Lseek,
        63 => SysOp::Read,
        64 => SysOp::Write,
        66 => SysOp::Writev,
        67 => SysOp::Pread64,
        73 => SysOp::Ppoll,
        78 => SysOp::Readlinkat,
        79 => SysOp::Newfstatat,
        80 => SysOp::Fstat,
        93 => SysOp::Exit,
        94 => SysOp::ExitGroup,
        96 => SysOp::SetTidAddress,
        98 => SysOp::Futex,
        99 => SysOp::SetRobustList,
        101 | 115 => SysOp::Nanosleep,
        113 => SysOp::ClockGettime,
        123 => SysOp::SchedGetaffinity,
        124 => SysOp::SchedYield,
        131 => SysOp::Tgkill,
        132 => SysOp::Sigaltstack,
        134 => SysOp::RtSigaction,
        135 => SysOp::RtSigprocmask,
        139 => SysOp::RtSigreturn,
        160 => SysOp::Uname,
        167 => SysOp::Prctl,
        172 => SysOp::Getpid,
        173 => SysOp::Getppid,
        174 => SysOp::Getuid,
        175 => SysOp::Geteuid,
        176 => SysOp::Getgid,
        177 => SysOp::Getegid,
        178 => SysOp::Gettid,
        214 => SysOp::Brk,
        215 => SysOp::Munmap,
        220 => SysOp::Clone,
        221 => SysOp::Execve,
        222 => SysOp::Mmap,
        226 => SysOp::Mprotect,
        233 => SysOp::Madvise,
        260 => SysOp::Wait4,
        261 => SysOp::Prlimit64,
        278 => SysOp::Getrandom,
        291 => SysOp::Statx,
        293 => SysOp::Rseq,
        439 => SysOp::Faccessat2,
        _ => SysOp::Unknown,
    }
}

/// Map a raw negated-errno syscall result to the register values of `conv`.
///
/// For [`SyscallErrorConvention::NegatedReturn`] the value is passed through unchanged. For
/// MIPS and PowerPC a result in `-4095..=-1` becomes the positive errno plus the error flag
/// ([`MIPS_A3_ERROR`] / [`PPC_CR0_SO_MASK`]); MIPS errnos are additionally renumbered into the
/// MIPS errno table (e.g. generic `ENOSYS` 38 becomes 89). Any other result is returned
/// unchanged with a zero flag.
#[must_use]
pub const fn encode_syscall_result(conv: SyscallErrorConvention, ret: i64) -> ExtSyscallResult {
    let is_err = ret >= -MAX_ERRNO && ret < 0;
    let raw = u64::from_ne_bytes(ret.to_ne_bytes());
    let errno = ret.unsigned_abs();
    let err_value = match conv {
        SyscallErrorConvention::NegatedReturn => {
            return ExtSyscallResult {
                value: raw,
                err_flag: None,
            };
        }
        SyscallErrorConvention::MipsA3Flag => MIPS_A3_ERROR,
        SyscallErrorConvention::PpcCr0So => PPC_CR0_SO_MASK,
    };
    if is_err {
        let value = match conv {
            SyscallErrorConvention::MipsA3Flag => crate::linux_user_errno::mips_errno(errno),
            SyscallErrorConvention::NegatedReturn | SyscallErrorConvention::PpcCr0So => errno,
        };
        ExtSyscallResult {
            value,
            err_flag: Some(err_value),
        }
    } else {
        ExtSyscallResult {
            value: raw,
            err_flag: Some(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use gndli_core::{AddressSpaceId, ArchId, Endianness};
    use gndli_sleigh::IsaInfo;

    use super::{
        ExtLinuxAbi, ExtSyscallResult, MIPS_A3_ERROR, PPC_CR0_SO_MASK, SyscallErrorConvention,
        encode_syscall_result,
    };
    use crate::linux_user::SysOp;

    const ALL: [ExtLinuxAbi; 5] = [
        ExtLinuxAbi::I386,
        ExtLinuxAbi::MipsO32,
        ExtLinuxAbi::MipsN64,
        ExtLinuxAbi::Ppc64,
        ExtLinuxAbi::LoongArch64,
    ];

    fn mock_isa(language_id: &str, arch: ArchId, addr_bits: u32) -> IsaInfo {
        IsaInfo {
            language_id: language_id.into(),
            arch,
            endian: Endianness::Big,
            addr_bits,
            spaces: Vec::new(),
            default_space: AddressSpaceId(0),
            const_space: AddressSpaceId(1),
            register_space: AddressSpaceId(2),
            unique_space: AddressSpaceId(3),
            registers: gndli_sleigh::RegisterMap::new(AddressSpaceId(2), Vec::new()),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: None,
            stack_pointer: None,
            default_context: gndli_sleigh::ContextState::ZERO,
            noflow_mask: gndli_sleigh::ContextState::ZERO,
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        }
    }

    /// Expected raw numbers of a fixed set of core syscalls for one ABI.
    struct CoreNums {
        abi: ExtLinuxAbi,
        exit: u64,
        exit_group: u64,
        read: u64,
        write: u64,
        openat: u64,
        mmap: u64,
        brk: u64,
        clone: u64,
    }

    const CORE: [CoreNums; 5] = [
        CoreNums {
            abi: ExtLinuxAbi::I386,
            exit: 1,
            exit_group: 252,
            read: 3,
            write: 4,
            openat: 295,
            mmap: 192,
            brk: 45,
            clone: 120,
        },
        CoreNums {
            abi: ExtLinuxAbi::MipsO32,
            exit: 4001,
            exit_group: 4246,
            read: 4003,
            write: 4004,
            openat: 4288,
            mmap: 4090,
            brk: 4045,
            clone: 4120,
        },
        CoreNums {
            abi: ExtLinuxAbi::MipsN64,
            exit: 5058,
            exit_group: 5205,
            read: 5000,
            write: 5001,
            openat: 5247,
            mmap: 5009,
            brk: 5012,
            clone: 5055,
        },
        CoreNums {
            abi: ExtLinuxAbi::Ppc64,
            exit: 1,
            exit_group: 234,
            read: 3,
            write: 4,
            openat: 286,
            mmap: 90,
            brk: 45,
            clone: 120,
        },
        CoreNums {
            abi: ExtLinuxAbi::LoongArch64,
            exit: 93,
            exit_group: 94,
            read: 63,
            write: 64,
            openat: 56,
            mmap: 222,
            brk: 214,
            clone: 220,
        },
    ];

    #[test]
    fn core_syscall_numbers_per_abi() {
        for c in &CORE {
            let abi = c.abi;
            assert!(matches!(abi.decode(c.exit), SysOp::Exit), "{abi:?} exit");
            assert!(
                matches!(abi.decode(c.exit_group), SysOp::ExitGroup),
                "{abi:?} exit_group"
            );
            assert!(matches!(abi.decode(c.read), SysOp::Read), "{abi:?} read");
            assert!(matches!(abi.decode(c.write), SysOp::Write), "{abi:?} write");
            assert!(
                matches!(abi.decode(c.openat), SysOp::Openat),
                "{abi:?} openat"
            );
            if abi == ExtLinuxAbi::I386 {
                assert!(matches!(abi.decode(c.mmap), SysOp::Mmap2), "{abi:?} mmap2");
            } else {
                assert!(matches!(abi.decode(c.mmap), SysOp::Mmap), "{abi:?} mmap");
            }
            assert!(matches!(abi.decode(c.brk), SysOp::Brk), "{abi:?} brk");
            assert!(matches!(abi.decode(c.clone), SysOp::Clone), "{abi:?} clone");
        }
    }

    #[test]
    fn i386_specific_numbers() {
        let a = ExtLinuxAbi::I386;
        assert!(matches!(a.decode(90), SysOp::OldMmap));
        assert!(matches!(a.decode(5), SysOp::Open));
        assert!(matches!(a.decode(106), SysOp::Stat));
        assert!(matches!(a.decode(107), SysOp::Lstat));
        assert!(matches!(a.decode(195), SysOp::Stat64));
        assert!(matches!(a.decode(196), SysOp::Lstat64));
        assert!(matches!(a.decode(197), SysOp::Fstat64));
        assert!(matches!(a.decode(300), SysOp::Fstatat64));
        assert!(matches!(a.decode(140), SysOp::Llseek));
        assert!(matches!(a.decode(243), SysOp::SetThreadArea));
        assert!(matches!(a.decode(384), SysOp::ArchPrctl));
        assert!(matches!(a.decode(199), SysOp::Getuid));
        assert!(matches!(a.decode(221), SysOp::Fcntl));
        assert!(matches!(a.decode(403), SysOp::ClockGettime64));
        assert!(matches!(a.decode(422), SysOp::Futex));
        assert!(matches!(a.decode(439), SysOp::Faccessat2));
        assert!(matches!(a.decode(191), SysOp::Ugetrlimit));
        assert!(matches!(a.decode(76), SysOp::Unknown));
    }

    #[test]
    fn mips_specific_numbers() {
        let o = ExtLinuxAbi::MipsO32;
        assert!(matches!(o.decode(4210), SysOp::Mmap2));
        assert!(matches!(o.decode(4283), SysOp::SetThreadArea));
        assert!(matches!(o.decode(4147), SysOp::Cacheflush));
        assert!(matches!(o.decode(4162), SysOp::SchedYield));
        assert!(matches!(o.decode(4213), SysOp::Stat64));
        assert!(matches!(o.decode(4293), SysOp::Fstatat64));
        assert!(matches!(o.decode(4140), SysOp::Llseek));
        assert!(matches!(o.decode(4076), SysOp::Ugetrlimit));
        // Numbers below the O32 base (including N64 and raw generic numbers) are not O32.
        assert!(matches!(o.decode(3), SysOp::Unknown));
        assert!(matches!(o.decode(0), SysOp::Unknown));
        assert!(matches!(o.decode(4000), SysOp::Unknown));

        let n = ExtLinuxAbi::MipsN64;
        assert!(matches!(n.decode(5242), SysOp::SetThreadArea));
        assert!(matches!(n.decode(5252), SysOp::Newfstatat));
        assert!(matches!(n.decode(5308), SysOp::Getdents64));
        assert!(matches!(n.decode(5268), SysOp::SetRobustList));
        assert!(matches!(n.decode(5272), SysOp::EpollWait));
        assert!(matches!(n.decode(5439), SysOp::Faccessat2));
        assert!(matches!(n.decode(5004), SysOp::Stat));
        assert!(matches!(n.decode(5006), SysOp::Lstat));
        assert!(matches!(n.decode(4001), SysOp::Unknown));
        assert!(matches!(n.decode(58), SysOp::Unknown));
    }

    #[test]
    fn ppc64_and_loongarch64_specific_numbers() {
        let p = ExtLinuxAbi::Ppc64;
        assert!(matches!(p.decode(291), SysOp::Newfstatat));
        assert!(matches!(p.decode(172), SysOp::RtSigreturn));
        assert!(matches!(p.decode(189), SysOp::Vfork));
        assert!(matches!(p.decode(190), SysOp::Ugetrlimit));
        assert!(matches!(p.decode(202), SysOp::Getdents64));
        assert!(matches!(p.decode(387), SysOp::Rseq));
        assert!(matches!(p.decode(192), SysOp::Unknown));

        let l = ExtLinuxAbi::LoongArch64;
        assert!(matches!(l.decode(17), SysOp::Getcwd));
        assert!(matches!(l.decode(48), SysOp::Faccessat));
        assert!(matches!(l.decode(61), SysOp::Getdents64));
        assert!(matches!(l.decode(67), SysOp::Pread64));
        assert!(matches!(l.decode(79), SysOp::Newfstatat));
        // `riscv_hwprobe` is RISC-V only.
        assert!(matches!(l.decode(258), SysOp::Unknown));
    }

    #[test]
    fn every_new_sysop_is_reachable_on_some_abi() {
        let reachable = |want: fn(SysOp) -> bool| {
            ALL.iter()
                .any(|abi| (0..6000u64).any(|num| want(abi.decode(num))))
        };
        assert!(reachable(|op| matches!(op, SysOp::Open)));
        assert!(reachable(|op| matches!(op, SysOp::Stat)));
        assert!(reachable(|op| matches!(op, SysOp::Lstat)));
        assert!(reachable(|op| matches!(op, SysOp::Stat64)));
        assert!(reachable(|op| matches!(op, SysOp::Lstat64)));
        assert!(reachable(|op| matches!(op, SysOp::Pread64)));
        assert!(reachable(|op| matches!(op, SysOp::Faccessat)));
        assert!(reachable(|op| matches!(op, SysOp::Faccessat2)));
        assert!(reachable(|op| matches!(op, SysOp::Getdents64)));
        assert!(reachable(|op| matches!(op, SysOp::Readlink)));
        assert!(reachable(|op| matches!(op, SysOp::SetThreadArea)));
        assert!(reachable(|op| matches!(op, SysOp::Getcwd)));
        assert!(reachable(|op| matches!(op, SysOp::Dup)));
        assert!(reachable(|op| matches!(op, SysOp::Dup3)));
        assert!(reachable(|op| matches!(op, SysOp::Llseek)));
        assert!(reachable(|op| matches!(op, SysOp::OldMmap)));
    }

    #[test]
    fn unknown_numbers_decode_to_unknown() {
        for abi in ALL {
            assert!(matches!(abi.decode(u64::MAX), SysOp::Unknown), "{abi:?}");
            assert!(matches!(abi.decode(100_000), SysOp::Unknown), "{abi:?}");
        }
    }

    #[test]
    fn encode_negated_return_passes_through() {
        let c = SyscallErrorConvention::NegatedReturn;
        assert_eq!(
            encode_syscall_result(c, -2),
            ExtSyscallResult {
                value: (-2i64).cast_unsigned(),
                err_flag: None
            }
        );
        assert_eq!(
            encode_syscall_result(c, 7),
            ExtSyscallResult {
                value: 7,
                err_flag: None
            }
        );
    }

    #[test]
    fn encode_flag_conventions() {
        // MIPS renumbers errnos above ERANGE: generic ENOSYS (38) is MIPS 89.
        for (conv, flag, enosys) in [
            (SyscallErrorConvention::MipsA3Flag, MIPS_A3_ERROR, 89),
            (SyscallErrorConvention::PpcCr0So, PPC_CR0_SO_MASK, 38),
        ] {
            assert_eq!(
                encode_syscall_result(conv, -38),
                ExtSyscallResult {
                    value: enosys,
                    err_flag: Some(flag)
                }
            );
            assert_eq!(
                encode_syscall_result(conv, -1),
                ExtSyscallResult {
                    value: 1,
                    err_flag: Some(flag)
                }
            );
            assert_eq!(
                encode_syscall_result(conv, -4095),
                ExtSyscallResult {
                    value: 4095,
                    err_flag: Some(flag)
                }
            );
            assert_eq!(
                encode_syscall_result(conv, 0),
                ExtSyscallResult {
                    value: 0,
                    err_flag: Some(0)
                }
            );
            assert_eq!(
                encode_syscall_result(conv, 0x7fff_0000),
                ExtSyscallResult {
                    value: 0x7fff_0000,
                    err_flag: Some(0)
                }
            );
            // Below -4095 is a valid (e.g. high mmap address) result, not an error.
            assert_eq!(
                encode_syscall_result(conv, -4096),
                ExtSyscallResult {
                    value: (-4096i64).cast_unsigned(),
                    err_flag: Some(0)
                }
            );
        }
        assert_eq!(PPC_CR0_SO_MASK, 1);
    }

    #[test]
    fn detect_on_mock_isa() {
        let d = |id: &str, arch: ArchId, bits: u32| ExtLinuxAbi::detect(&mock_isa(id, arch, bits));
        assert_eq!(
            d("x86:LE:32:default", ArchId::X86, 32),
            Some(ExtLinuxAbi::I386)
        );
        assert_eq!(
            d("MIPS:BE:32:default", ArchId::Mips32, 32),
            Some(ExtLinuxAbi::MipsO32)
        );
        assert_eq!(
            d("MIPS:LE:64:default", ArchId::Mips64, 64),
            Some(ExtLinuxAbi::MipsN64)
        );
        assert_eq!(
            d("PowerPC:BE:64:default", ArchId::Custom(7), 64),
            Some(ExtLinuxAbi::Ppc64)
        );
        assert_eq!(
            d("powerpc:LE:64:default", ArchId::Custom(7), 64),
            Some(ExtLinuxAbi::Ppc64)
        );
        assert_eq!(d("PowerPC:BE:32:default", ArchId::Custom(7), 32), None);
        assert_eq!(
            d("MIPS:BE:64:64-32addr", ArchId::Mips64, 32),
            None,
            "N32 fails closed"
        );
        assert_eq!(
            d("Loongarch:LE:64:lp64d", ArchId::Custom(9), 64),
            Some(ExtLinuxAbi::LoongArch64)
        );
        assert_eq!(
            d("LOONGARCH:LE:64:lp64f", ArchId::Custom(9), 64),
            Some(ExtLinuxAbi::LoongArch64)
        );
        assert_eq!(d("Loongarch:LE:32:ilp32d", ArchId::Custom(9), 32), None);
        assert_eq!(d("x86:LE:64:default", ArchId::X86_64, 64), None);
        assert_eq!(d("AARCH64:LE:64:v8A", ArchId::Aarch64, 64), None);
        assert_eq!(d("Power", ArchId::Custom(1), 64), None);
        assert_eq!(d("", ArchId::Custom(1), 64), None);
    }

    #[test]
    fn register_tables() {
        let i = ExtLinuxAbi::I386.regs();
        assert_eq!(i.num, ["EAX"]);
        assert_eq!(i.args[0], ["EBX"]);
        assert_eq!(i.args[5], ["EBP"]);
        assert!(i.err_flag.is_none());

        let o = ExtLinuxAbi::MipsO32.regs();
        assert_eq!(o.num, ["v0"]);
        assert_eq!(o.args[3], ["a3"]);
        assert!(o.args[4].is_empty() && o.args[5].is_empty());
        assert_eq!(o.err_flag, Some(&["a3"][..]));

        let n = ExtLinuxAbi::MipsN64.regs();
        assert_eq!(n.args[4][0], "t0");
        assert_eq!(n.args[5][0], "t1");
        assert_eq!(n.err_flag, Some(&["a3"][..]));

        let p = ExtLinuxAbi::Ppc64.regs();
        assert_eq!(p.num, ["r0"]);
        assert_eq!(p.args[0], ["r3"]);
        assert_eq!(p.args[5], ["r8"]);
        assert_eq!(p.ret, ["r3"]);
        assert_eq!(p.err_flag, Some(&["cr0"][..]));

        let l = ExtLinuxAbi::LoongArch64.regs();
        assert_eq!(l.num, ["a7"]);
        assert_eq!(l.args[5], ["a5"]);
        assert_eq!(l.ret, ["a0"]);

        for abi in ALL {
            let r = abi.regs();
            assert_eq!(
                r.err_flag.is_some(),
                abi.error_convention() != SyscallErrorConvention::NegatedReturn,
                "{abi:?}"
            );
            assert!(!abi.stack_pointer_names().is_empty(), "{abi:?}");
            let stack_args = r.args.iter().filter(|a| a.is_empty()).count();
            assert_eq!(
                stack_args > 0,
                abi.o32_stack_arg_offset().is_some(),
                "{abi:?}"
            );
        }
    }

    #[test]
    fn misc_metadata() {
        assert_eq!(ExtLinuxAbi::MipsO32.o32_stack_arg_offset(), Some(16));
        assert_eq!(ExtLinuxAbi::MipsN64.o32_stack_arg_offset(), None);
        assert_eq!(ExtLinuxAbi::I386.stack_pointer_names(), ["ESP"]);
        assert_eq!(ExtLinuxAbi::Ppc64.stack_pointer_names(), ["r1"]);
        assert_eq!(ExtLinuxAbi::I386.uname_machine(false), "i686");
        assert_eq!(ExtLinuxAbi::MipsO32.uname_machine(true), "mips");
        assert_eq!(ExtLinuxAbi::MipsN64.uname_machine(false), "mips64");
        assert_eq!(ExtLinuxAbi::Ppc64.uname_machine(true), "ppc64");
        assert_eq!(ExtLinuxAbi::Ppc64.uname_machine(false), "ppc64le");
        assert_eq!(ExtLinuxAbi::LoongArch64.uname_machine(false), "loongarch64");
        assert_eq!(ExtLinuxAbi::I386.elf_machine(), 3);
        assert_eq!(ExtLinuxAbi::MipsO32.elf_machine(), 8);
        assert_eq!(ExtLinuxAbi::MipsN64.elf_machine(), 8);
        assert_eq!(ExtLinuxAbi::Ppc64.elf_machine(), 21);
        assert_eq!(ExtLinuxAbi::LoongArch64.elf_machine(), 258);
        assert_eq!(
            ExtLinuxAbi::Ppc64.error_convention(),
            SyscallErrorConvention::PpcCr0So
        );
        assert_eq!(
            ExtLinuxAbi::MipsN64.error_convention(),
            SyscallErrorConvention::MipsA3Flag
        );
        assert_eq!(
            ExtLinuxAbi::I386.error_convention(),
            SyscallErrorConvention::NegatedReturn
        );
    }
}
