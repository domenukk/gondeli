// SPDX-License-Identifier: MIT OR Apache-2.0
//! XNU Mach trap implementations for [`DarwinUserEnv`] (`arm64` & `x86_64`).

use gndli_core::{Address, Endianness};
use gndli_sleigh::IsaInfo;

use crate::darwin_user::{
    DarwinUserEnv, MACH_HOST_SELF_PORT, MACH_TASK_SELF_PORT, MACH_THREAD_SELF_PORT,
    MAX_DARWIN_VM_BYTES,
};
use crate::error::EmuExit;
use crate::linux_user_stack::align_up;
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;

/// `KERN_SUCCESS`.
pub const KERN_SUCCESS: u64 = 0;
/// `KERN_INVALID_ADDRESS`.
pub const KERN_INVALID_ADDRESS: u64 = 1;
/// `KERN_NO_SPACE`.
pub const KERN_NO_SPACE: u64 = 3;
/// `KERN_INVALID_ARGUMENT`.
pub const KERN_INVALID_ARGUMENT: u64 = 4;
/// `KERN_FAILURE`.
pub const KERN_FAILURE: u64 = 5;

/// Mach trap number for `mach_absolute_time`.
pub const MACH_TRAP_ABSOLUTE_TIME: i64 = -3;
/// Mach trap number for `_kernelrpc_mach_vm_allocate_trap`.
pub const MACH_TRAP_VM_ALLOCATE: i64 = -10;
/// Mach trap number for `_kernelrpc_mach_vm_deallocate_trap`.
pub const MACH_TRAP_VM_DEALLOCATE: i64 = -12;
/// Mach trap number for `_kernelrpc_mach_vm_protect_trap`.
pub const MACH_TRAP_VM_PROTECT: i64 = -14;
/// Mach trap number for `mach_reply_port`.
pub const MACH_TRAP_REPLY_PORT: i64 = -26;
/// Mach trap number for `thread_self_trap`.
pub const MACH_TRAP_THREAD_SELF: i64 = -27;
/// Mach trap number for `task_self_trap`.
pub const MACH_TRAP_TASK_SELF: i64 = -28;
/// Mach trap number for `host_self_trap`.
pub const MACH_TRAP_HOST_SELF: i64 = -29;
/// Mach trap number for `mach_msg_trap`.
pub const MACH_TRAP_MACH_MSG: i64 = -31;
/// Mach trap number for `mach_msg_overwrite_trap`.
pub const MACH_TRAP_MACH_MSG_OVERWRITE: i64 = -32;

/// `VM_FLAGS_ANYWHERE`.
const VM_FLAGS_ANYWHERE: u64 = 0x0001;
/// MIG message ID for `mach_vm_allocate`.
const MIG_MACH_VM_ALLOCATE: u32 = 4800;
/// MIG message ID for `mach_vm_deallocate`.
const MIG_MACH_VM_DEALLOCATE: u32 = 4801;

/// Dispatch a negative XNU Mach trap number.
pub(crate) fn dispatch_mach_trap(
    env: &mut DarwinUserEnv,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    trap_num: i64,
    args: &[u64; 6],
) -> Result<u64, EmuExit> {
    let space = isa.default_space;
    match trap_num {
        MACH_TRAP_ABSOLUTE_TIME => Ok(cpu.icount.saturating_add(1)),
        MACH_TRAP_VM_ALLOCATE => {
            // _kernelrpc_mach_vm_allocate_trap(target, addr_inout_ptr, size, flags)
            let addr_ptr = args[1];
            let size = args[2];
            let flags = args[3];
            if addr_ptr == 0 || size == 0 || size > MAX_DARWIN_VM_BYTES {
                return Ok(KERN_INVALID_ARGUMENT);
            }
            let Ok(hint) = mmu
                .read_int(Address::new(space, addr_ptr), 8, Endianness::Little)
                .map(|v| v as u64)
            else {
                return Ok(KERN_INVALID_ADDRESS);
            };
            let fixed = (flags & VM_FLAGS_ANYWHERE) == 0 && hint != 0;
            let req_hint = if fixed { hint } else { 0 };
            let Some(base) = env.alloc_anonymous_pages(
                mmu,
                space,
                req_hint,
                size,
                PagePerm::RW | PagePerm::INIT,
                fixed,
            ) else {
                return Ok(KERN_NO_SPACE);
            };
            if mmu
                .write_int(
                    Address::new(space, addr_ptr),
                    u128::from(base),
                    8,
                    Endianness::Little,
                )
                .is_err()
            {
                return Ok(KERN_INVALID_ADDRESS);
            }
            Ok(KERN_SUCCESS)
        }
        MACH_TRAP_VM_DEALLOCATE => {
            // _kernelrpc_mach_vm_deallocate_trap(target, address, size)
            let addr = args[1];
            let size = args[2];
            if size == 0 {
                return Ok(KERN_SUCCESS);
            }
            if size > MAX_DARWIN_VM_BYTES {
                return Ok(KERN_INVALID_ARGUMENT);
            }
            let aligned = addr & !(PAGE_SIZE as u64 - 1);
            let len = align_up(size + (addr - aligned), PAGE_SIZE as u64);
            if mmu.unmap_range(Address::new(space, aligned), len).is_err() {
                return Ok(KERN_INVALID_ADDRESS);
            }
            Ok(KERN_SUCCESS)
        }
        MACH_TRAP_VM_PROTECT => {
            // _kernelrpc_mach_vm_protect_trap(target, address, size, set_max, new_prot)
            let addr = args[1];
            let size = args[2];
            let new_prot = args[4];
            if size == 0 || size > MAX_DARWIN_VM_BYTES {
                return Ok(KERN_INVALID_ARGUMENT);
            }
            let aligned = addr & !(PAGE_SIZE as u64 - 1);
            let len = align_up(size + (addr - aligned), PAGE_SIZE as u64);
            let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
            if new_prot & 1 != 0 {
                bits |= PagePerm::READ.bits();
            }
            if new_prot & 2 != 0 {
                bits |= PagePerm::WRITE.bits();
            }
            if new_prot & 4 != 0 {
                bits |= PagePerm::EXEC.bits();
            }
            if mmu
                .protect_range(
                    Address::new(space, aligned),
                    len,
                    PagePerm::from_bits_retain(bits),
                )
                .is_err()
            {
                return Ok(KERN_INVALID_ADDRESS);
            }
            Ok(KERN_SUCCESS)
        }
        MACH_TRAP_REPLY_PORT => {
            let port = env.next_mach_port;
            env.next_mach_port = env.next_mach_port.saturating_add(0x100);
            Ok(u64::from(port))
        }
        MACH_TRAP_THREAD_SELF => Ok(u64::from(MACH_THREAD_SELF_PORT)),
        MACH_TRAP_TASK_SELF => Ok(u64::from(MACH_TASK_SELF_PORT)),
        MACH_TRAP_HOST_SELF => Ok(u64::from(MACH_HOST_SELF_PORT)),
        MACH_TRAP_MACH_MSG | MACH_TRAP_MACH_MSG_OVERWRITE => {
            handle_mach_msg(env, mmu, space, args[0], args[1], args[2], args[3])
        }
        _ => Ok(KERN_FAILURE),
    }
}

fn handle_mach_msg(
    env: &mut DarwinUserEnv,
    mmu: &mut SoftMmu,
    space: gndli_core::AddressSpaceId,
    msg_addr: u64,
    _option: u64,
    send_size: u64,
    rcv_size: u64,
) -> Result<u64, EmuExit> {
    if msg_addr == 0 {
        return Ok(KERN_INVALID_ADDRESS);
    }
    // mach_msg_header_t is 24 bytes:
    // +0: msgh_bits (u32), +4: msgh_size (u32), +8: msgh_remote_port (u32),
    // +12: msgh_local_port (u32), +16: msgh_voucher_port (u32), +20: msgh_id (i32).
    if send_size >= 24 {
        let Ok(msgh_id) = mmu
            .read_int(Address::new(space, msg_addr + 20), 4, Endianness::Little)
            .map(|v| v as u32)
        else {
            return Ok(KERN_INVALID_ADDRESS);
        };
        if msgh_id == MIG_MACH_VM_ALLOCATE && send_size >= 48 && rcv_size >= 44 {
            // Request body after 24-byte header + 8-byte NDR: address(u64) @ +32, size(u64) @ +40, flags(u32) @ +48.
            let hint = mmu
                .read_int(Address::new(space, msg_addr + 32), 8, Endianness::Little)
                .map_or(0, |v| v as u64);
            let size = mmu
                .read_int(Address::new(space, msg_addr + 40), 8, Endianness::Little)
                .map_or(0, |v| v as u64);
            let flags = if send_size >= 52 {
                mmu.read_int(Address::new(space, msg_addr + 48), 4, Endianness::Little)
                    .map_or(VM_FLAGS_ANYWHERE, |v| v as u64)
            } else {
                VM_FLAGS_ANYWHERE
            };
            let fixed = (flags & VM_FLAGS_ANYWHERE) == 0 && hint != 0;
            let (rc, out_addr) = match env.alloc_anonymous_pages(
                mmu,
                space,
                if fixed { hint } else { 0 },
                size,
                PagePerm::RW | PagePerm::INIT,
                fixed,
            ) {
                Some(a) => (KERN_SUCCESS as u32, a),
                None => (KERN_NO_SPACE as u32, 0),
            };
            let _ok1 = mmu.write_int(
                Address::new(space, msg_addr + 20),
                u128::from(msgh_id + 100),
                4,
                Endianness::Little,
            );
            let _ok2 = mmu.write_int(
                Address::new(space, msg_addr + 32),
                u128::from(rc),
                4,
                Endianness::Little,
            );
            let _ok3 = mmu.write_int(
                Address::new(space, msg_addr + 36),
                u128::from(out_addr),
                8,
                Endianness::Little,
            );
            return Ok(KERN_SUCCESS);
        }
        if msgh_id == MIG_MACH_VM_DEALLOCATE && send_size >= 48 && rcv_size >= 36 {
            let addr = mmu
                .read_int(Address::new(space, msg_addr + 32), 8, Endianness::Little)
                .map_or(0, |v| v as u64);
            let size = mmu
                .read_int(Address::new(space, msg_addr + 40), 8, Endianness::Little)
                .map_or(0, |v| v as u64);
            let rc = if size > MAX_DARWIN_VM_BYTES {
                KERN_INVALID_ARGUMENT as u32
            } else if size > 0 {
                let aligned = addr & !(PAGE_SIZE as u64 - 1);
                match size.checked_add(addr - aligned) {
                    Some(span) => {
                        let len = align_up(span, PAGE_SIZE as u64);
                        if len == 0 || aligned.checked_add(len).is_none() {
                            KERN_INVALID_ARGUMENT as u32
                        } else if mmu.unmap_range(Address::new(space, aligned), len).is_ok() {
                            KERN_SUCCESS as u32
                        } else {
                            KERN_INVALID_ADDRESS as u32
                        }
                    }
                    None => KERN_INVALID_ARGUMENT as u32,
                }
            } else {
                KERN_SUCCESS as u32
            };
            let _ok1 = mmu.write_int(
                Address::new(space, msg_addr + 20),
                u128::from(msgh_id + 100),
                4,
                Endianness::Little,
            );
            let _ok2 = mmu.write_int(
                Address::new(space, msg_addr + 32),
                u128::from(rc),
                4,
                Endianness::Little,
            );
            return Ok(KERN_SUCCESS);
        }
        if rcv_size >= 36 {
            // Generic MIG reply: reply_id = req_id + 100, RetCode = KERN_SUCCESS (0).
            let _ok1 = mmu.write_int(
                Address::new(space, msg_addr + 20),
                u128::from(msgh_id.saturating_add(100)),
                4,
                Endianness::Little,
            );
            let _ok2 = mmu.write_int(
                Address::new(space, msg_addr + 32),
                0u128,
                4,
                Endianness::Little,
            );
        }
    }
    Ok(KERN_SUCCESS)
}
