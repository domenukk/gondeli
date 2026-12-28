// SPDX-License-Identifier: MIT OR Apache-2.0
//! SysV/Linux initial stack setup, auxv constants, and TLS pointer helpers for [`LinuxUserEnv`].

use gndli_core::{Address, ArchId};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user::LinuxUserEnv;
use crate::linux_user_proc::set_sp_reg;
use crate::linux_user_threads::default_hwcap;
use crate::mem::SoftMmu;
use crate::overlay_handlers::splitmix64;
use crate::state::CpuState;

/// Default initial `brk` heap base address.
pub const DEFAULT_BRK_BASE: u64 = 0x1000_0000;

/// Default anonymous `mmap` allocation base address.
pub const DEFAULT_MMAP_BASE: u64 = 0x4000_0000;

/// Default initial guest stack top address.
pub const DEFAULT_STACK_TOP: u64 = 0x7fff_0000;

/// Linux auxiliary vector key: end of vector.
pub const AT_NULL: u64 = 0;
/// Linux auxiliary vector key: program headers address in memory.
pub const AT_PHDR: u64 = 3;
/// Linux auxiliary vector key: size of one program header entry.
pub const AT_PHENT: u64 = 4;
/// Linux auxiliary vector key: number of program headers.
pub const AT_PHNUM: u64 = 5;
/// Linux auxiliary vector key: system page size.
pub const AT_PAGESZ: u64 = 6;
/// Linux auxiliary vector key: base address of interpreter (or `0` for static-PIE).
pub const AT_BASE: u64 = 7;
/// Linux auxiliary vector key: entry point of program.
pub const AT_ENTRY: u64 = 9;
/// Linux auxiliary vector key: real UID.
pub const AT_UID: u64 = 11;
/// Linux auxiliary vector key: effective UID.
pub const AT_EUID: u64 = 12;
/// Linux auxiliary vector key: real GID.
pub const AT_GID: u64 = 13;
/// Linux auxiliary vector key: effective GID.
pub const AT_EGID: u64 = 14;
/// Linux auxiliary vector key: architecture hardware capabilities bitmask.
pub const AT_HWCAP: u64 = 16;
/// Linux auxiliary vector key: `times()` clock frequency (`100` Hz).
pub const AT_CLKTCK: u64 = 17;
/// Linux auxiliary vector key: secure-mode boolean (`0`).
pub const AT_SECURE: u64 = 23;
/// Linux auxiliary vector key: 16 random bytes pointer.
pub const AT_RANDOM: u64 = 25;
/// Linux auxiliary vector key: filename string pointer (`argv[0]`).
pub const AT_EXECFN: u64 = 31;

impl LinuxUserEnv {
    /// Populate a SysV/Linux initial user stack frame (`argc`, `argv`, `NULL`, `envp`, `NULL`,
    /// `auxv`, `(0, 0)`) ending below `stack_top` and assign the ISA's stack pointer register.
    ///
    /// Caller must ensure the stack region covering `stack_top` is already mapped RW.
    // HYGIENE: public SysV initial-stack builder takes explicit Linux ABI frame fields
    #[expect(clippy::too_many_arguments)]
    pub fn setup_initial_stack(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        stack_top: u64,
        argv: &[&str],
        envp: &[&str],
        extra_auxv: &[(u64, u64)],
    ) -> Result<u64, EmuExit> {
        let space = isa.default_space;
        let ptr_size: usize = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;
        let mut sp = stack_top & !15;

        // 1. Write 16 deterministic `AT_RANDOM` bytes.
        let mut rand_bytes = [0u8; 16];
        for chunk in rand_bytes.as_chunks_mut::<8>().0 {
            self.rng_state = splitmix64(self.rng_state);
            chunk.copy_from_slice(&self.rng_state.to_le_bytes());
        }
        sp = sp
            .checked_sub(16)
            .ok_or_else(|| EmuExit::HostTrap("initial stack underflow".to_string()))?;
        let at_random_addr = sp;
        mmu.write_bytes(Address::new(space, sp), &rand_bytes)
            .map_err(|f| f.into_emu_exit())?;

        // 2. Write NUL-terminated argv and envp strings.
        let mut env_ptrs = Vec::with_capacity(envp.len());
        for s in envp.iter().rev() {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            sp = sp
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| EmuExit::HostTrap("initial stack underflow".to_string()))?;
            mmu.write_bytes(Address::new(space, sp), &bytes)
                .map_err(|f| f.into_emu_exit())?;
            env_ptrs.push(sp);
        }
        env_ptrs.reverse();

        let mut arg_ptrs = Vec::with_capacity(argv.len());
        for s in argv.iter().rev() {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            sp = sp
                .checked_sub(bytes.len() as u64)
                .ok_or_else(|| EmuExit::HostTrap("initial stack underflow".to_string()))?;
            mmu.write_bytes(Address::new(space, sp), &bytes)
                .map_err(|f| f.into_emu_exit())?;
            arg_ptrs.push(sp);
        }
        arg_ptrs.reverse();

        // 3. Build auxiliary vector with standard defaults plus caller entries (no duplicates).
        let mut auxv: Vec<(u64, u64)> = extra_auxv.to_vec();
        let has_key = |v: &[(u64, u64)], key: u64| v.iter().any(|&(k, _)| k == key);
        for (k, v) in [
            (AT_PAGESZ, self.page_size),
            (AT_CLKTCK, 100),
            (AT_HWCAP, default_hwcap(isa.arch)),
            (AT_UID, u64::from(self.uid)),
            (AT_EUID, u64::from(self.uid)),
            (AT_GID, u64::from(self.gid)),
            (AT_EGID, u64::from(self.gid)),
            (AT_SECURE, u64::from(self.secure)),
            (AT_RANDOM, at_random_addr),
        ] {
            if !has_key(&auxv, k) {
                auxv.push((k, v));
            }
        }
        if let Some(&execfn) = arg_ptrs.first()
            && !has_key(&auxv, AT_EXECFN)
        {
            auxv.push((AT_EXECFN, execfn));
        }
        auxv.push((AT_NULL, 0));

        // 4. Compute exact 16-byte-aligned SP for the frame.
        let words = 1 + arg_ptrs.len() + 1 + env_ptrs.len() + 1 + auxv.len() * 2;
        let frame_bytes = (words * ptr_size) as u64;
        sp &= !(ptr_size as u64 - 1);
        sp = sp
            .checked_sub(frame_bytes)
            .ok_or_else(|| EmuExit::HostTrap("initial stack underflow".to_string()))?
            & !15;
        let final_sp = sp;

        // 5. Write frame entries upward from `final_sp`.
        let mut cursor = final_sp;
        let mut push_word = |val: u64| -> Result<(), EmuExit> {
            mmu.write_int(
                Address::new(space, cursor),
                u128::from(val),
                ptr_size,
                endian,
            )
            .map_err(|f| f.into_emu_exit())?;
            cursor += ptr_size as u64;
            Ok(())
        };
        push_word(arg_ptrs.len() as u64)?;
        for ptr in arg_ptrs {
            push_word(ptr)?;
        }
        push_word(0)?;
        for ptr in env_ptrs {
            push_word(ptr)?;
        }
        push_word(0)?;
        for (k, v) in auxv {
            push_word(k)?;
            push_word(v)?;
        }

        set_sp_reg(cpu, isa, final_sp)?;
        Ok(final_sp)
    }
}

pub(crate) fn set_opt_reg(cpu: &mut CpuState, isa: &IsaInfo, name: &str, val: u64) {
    if isa.registers.by_name(name).is_some() {
        let res = cpu.set_reg(isa, name, u128::from(val));
        debug_assert!(res.is_ok());
    }
}

pub(crate) fn write_cstr(dst: &mut [u8], s: &str) {
    let bytes = s.as_bytes();
    let n = bytes.len().min(dst.len().saturating_sub(1));
    dst[..n].copy_from_slice(&bytes[..n]);
    if n < dst.len() {
        dst[n] = 0;
    }
}

#[inline]
pub(crate) const fn align_up(val: u64, align: u64) -> u64 {
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

/// Set the TLS pointer register appropriate for `arch` directly on `cpu`.
pub fn set_tls_pointer(cpu: &mut CpuState, isa: &IsaInfo, addr: u64) {
    match isa.arch {
        ArchId::X86_64 => {
            cpu.seg_bases.fs_base = addr;
            set_opt_reg(cpu, isa, "FS_OFFSET", addr);
        }
        ArchId::Aarch64 => {
            cpu.seg_bases.tpidr_el0 = addr;
            set_opt_reg(cpu, isa, "TPIDR_EL0", addr);
            set_opt_reg(cpu, isa, "tpidr_el0", addr);
        }
        ArchId::Arm | ArchId::Thumb => {
            cpu.seg_bases.tpidruro = addr;
            cpu.seg_bases.tpidrurw = addr;
            set_opt_reg(cpu, isa, "TPIDRURO", addr);
            set_opt_reg(cpu, isa, "TPIDRURW", addr);
        }
        ArchId::Riscv64 | ArchId::Riscv32 => {
            set_opt_reg(cpu, isa, "tp", addr);
            set_opt_reg(cpu, isa, "x4", addr);
        }
        _ => {}
    }
}
