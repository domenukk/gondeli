// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Windows PE32+ (`x86_64`) and PE32 (`x86`) user-mode execution environment.
//!
//! Loads PE images (sections with RW/RX/R permissions, base relocations, and IAT thunk stubs),
//! builds synthetic `TEB`/`PEB`/`RTL_USER_PROCESS_PARAMETERS`/`PEB_LDR_DATA`, dispatches core
//! `kernel32.dll`, `ntdll.dll`, and `ucrtbase.dll`/`msvcrt.dll` APIs plus direct NT `syscall` /
//! `int 0x2e` traps, captures `stdout`/`stderr` + exit code, and strictly enforces
//! [`crate::HostFsPolicy`] confinement (100% `wasm32-unknown-unknown`-compatible and `#![forbid(unsafe_code)]`).

pub mod crt;
pub mod kernel32;
pub mod loader;
pub mod ntdll;
pub mod peb_teb;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user_config::{
    HostFsMode, LinuxUserConfig, LinuxUserConfigError, SharedInputSource, SharedOutputSink,
    StdioHooks,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::ConfinedRoot;
use crate::linux_user_stack::align_up;
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::overlay_handlers::{NondetSource, SyscallHandler, SyscallKind};
use crate::state::CpuState;

pub use loader::{Win32ExecRequest, Win32LoadError, Win32LoadReport, is_pe_image};

/// Synthetic standard input handle returned by `GetStdHandle(STD_INPUT_HANDLE)`.
pub const WIN32_STDIN_HANDLE: u64 = 0x10;
/// Synthetic standard output handle returned by `GetStdHandle(STD_OUTPUT_HANDLE)`.
pub const WIN32_STDOUT_HANDLE: u64 = 0x14;
/// Synthetic standard error handle returned by `GetStdHandle(STD_ERROR_HANDLE)`.
pub const WIN32_STDERR_HANDLE: u64 = 0x18;

/// Synthetic module handle returned by `GetModuleHandle("kernel32.dll")`.
pub const SYNTH_KERNEL32_BASE_64: u64 = 0x0000_7FFF_E000_0000;
/// Synthetic module handle returned by `GetModuleHandle("ntdll.dll")`.
pub const SYNTH_NTDLL_BASE_64: u64 = 0x0000_7FFF_E100_0000;
/// Synthetic module handle returned by `GetModuleHandle("ucrtbase.dll")`/`msvcrt.dll`.
pub const SYNTH_CRT_BASE_64: u64 = 0x0000_7FFF_E200_0000;

/// Synthetic 32-bit `kernel32.dll` handle.
pub const SYNTH_KERNEL32_BASE_32: u64 = 0x7600_0000;
/// Synthetic 32-bit `ntdll.dll` handle.
pub const SYNTH_NTDLL_BASE_32: u64 = 0x7700_0000;
/// Synthetic 32-bit `ucrtbase.dll`/`msvcrt.dll` handle.
pub const SYNTH_CRT_BASE_32: u64 = 0x7500_0000;

/// Base VA of the 64-bit IAT/GetProcAddress thunk stub table.
pub(crate) const STUB_REGION_BASE_64: u64 = 0x0000_7FFF_F200_0000;
/// Base VA of the 32-bit IAT/GetProcAddress thunk stub table.
pub(crate) const STUB_REGION_BASE_32: u64 = 0x7F00_0000;
/// Byte stride of each synthetic IAT thunk stub (`int 0x2e; ret [imm16]`).
pub(crate) const STUB_SLOT_STRIDE: u64 = 8;
/// Maximum number of synthetic thunk stubs allocated in one environment.
pub(crate) const MAX_THUNK_STUBS: u64 = 4_096;

/// Win32 `ERROR_SUCCESS`.
pub(crate) const ERROR_SUCCESS: u32 = 0;
/// Win32 `ERROR_FILE_NOT_FOUND`.
pub(crate) const ERROR_FILE_NOT_FOUND: u32 = 2;
/// Win32 `ERROR_ACCESS_DENIED`.
pub(crate) const ERROR_ACCESS_DENIED: u32 = 5;
/// Win32 `ERROR_INVALID_HANDLE`.
pub(crate) const ERROR_INVALID_HANDLE: u32 = 6;
/// Win32 `ERROR_NOT_ENOUGH_MEMORY`.
pub(crate) const ERROR_NOT_ENOUGH_MEMORY: u32 = 8;
/// Win32 `ERROR_WRITE_PROTECT`.
pub(crate) const ERROR_WRITE_PROTECT: u32 = 19;
/// Win32 `ERROR_FILE_EXISTS`.
pub(crate) const ERROR_FILE_EXISTS: u32 = 80;
/// Win32 `ERROR_INVALID_PARAMETER`.
pub(crate) const ERROR_INVALID_PARAMETER: u32 = 87;
/// Win32 `ERROR_INVALID_NAME`.
pub(crate) const ERROR_INVALID_NAME: u32 = 123;
/// Win32 `ERROR_MOD_NOT_FOUND`.
pub(crate) const ERROR_MOD_NOT_FOUND: u32 = 126;
/// Win32 `ERROR_PROC_NOT_FOUND`.
pub(crate) const ERROR_PROC_NOT_FOUND: u32 = 127;
/// Win32 `ERROR_ALREADY_EXISTS`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const ERROR_ALREADY_EXISTS: u32 = 183;

/// Maximum guest virtual allocation size (256 MiB).
pub(crate) const MAX_VM_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum guest file size (256 MiB).
pub(crate) const MAX_GUEST_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum I/O chunk size per single `ReadFile`/`WriteFile` call (16 MiB).
pub(crate) const MAX_IO_CHUNK: usize = 16 * 1024 * 1024;
/// Maximum number of Win32 TLS slots supported in the TEB.
pub(crate) const MAX_TLS_SLOTS: usize = 64;

/// Target API bound to a synthetic IAT or `GetProcAddress` thunk stub.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ThunkTarget {
    /// Entry-point return trampoline: exits the guest with the integer in `RAX`/`EAX`.
    EntryReturnExit,
    /// Imported or resolved DLL function.
    Api {
        /// Canonical normalized library family (`"kernel32"`, `"ntdll"`, `"crt"`, or raw lowercase).
        dll: String,
        /// Export symbol name (or `#<ordinal>`).
        name: String,
        /// Number of stack bytes popped by `ret imm16` on PE32 (`0` for PE32+ / cdecl).
        stdcall_bytes: u16,
    },
}

/// One live heap allocation block inside a synthetic Win32 heap.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapBlock {
    pub size: u64,
}

/// One synthetic Win32 heap (`GetProcessHeap` / `HeapCreate`).
#[derive(Clone, Debug)]
pub(crate) struct Win32Heap {
    pub cursor: u64,
    pub mapped_end: u64,
    pub blocks: BTreeMap<u64, HeapBlock>,
}

/// One tracked `VirtualAlloc` / `NtAllocateVirtualMemory` region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VirtualRegion {
    pub len: u64,
    pub protect: u32,
}

/// One open Win32 guest file handle.
#[derive(Clone, Debug)]
pub(crate) struct Win32File {
    pub data: Arc<Vec<u8>>,
    pub pos: u64,
    pub readable: bool,
    pub writable: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub host_path: Option<PathBuf>,
}

/// Deterministic Win32 PE32+ / PE32 user-mode execution environment.
#[derive(Clone, Debug)]
pub struct Win32UserEnv {
    pub(crate) is_64: bool,
    pub(crate) image_base: u64,
    pub(crate) teb_addr: u64,
    pub(crate) peb_addr: u64,
    pub(crate) cmdline_ansi_addr: u64,
    pub(crate) cmdline_wide_addr: u64,
    pub(crate) env_wide_addr: u64,
    pub(crate) env_ansi_addr: u64,
    pub(crate) iob_table_addr: u64,
    pub(crate) stub_base: u64,
    pub(crate) next_stub_index: u64,
    pub(crate) stubs_mapped_end: u64,
    pub(crate) thunks: BTreeMap<u64, ThunkTarget>,
    pub(crate) api_to_stub: BTreeMap<(String, String), u64>,
    pub(crate) default_heap_handle: u64,
    pub(crate) next_heap_handle: u64,
    pub(crate) heaps: BTreeMap<u64, Win32Heap>,
    pub(crate) vm_cursor: u64,
    pub(crate) vm_regions: BTreeMap<u64, VirtualRegion>,
    pub(crate) next_file_handle: u64,
    pub(crate) files: BTreeMap<u64, Win32File>,
    pub(crate) virtual_files: BTreeMap<String, Arc<Vec<u8>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) host_root: Option<ConfinedRoot>,
    pub(crate) host_fs_mode: HostFsMode,
    pub(crate) stdin: Vec<u8>,
    pub(crate) stdin_pos: usize,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) stdio: StdioHooks,
    pub(crate) last_error: u32,
    pub(crate) pid: u32,
    pub(crate) tid: u32,
    pub(crate) tls_allocated: [bool; MAX_TLS_SLOTS],
    pub(crate) tls_values: [u64; MAX_TLS_SLOTS],
    pub(crate) exit_code: Option<i32>,
}

impl Default for Win32UserEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl Win32UserEnv {
    /// Create a hermetic Win32 user-mode environment with deterministic defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            is_64: true,
            image_base: 0,
            teb_addr: 0,
            peb_addr: 0,
            cmdline_ansi_addr: 0,
            cmdline_wide_addr: 0,
            env_wide_addr: 0,
            env_ansi_addr: 0,
            iob_table_addr: 0,
            stub_base: STUB_REGION_BASE_64,
            next_stub_index: 0,
            stubs_mapped_end: STUB_REGION_BASE_64,
            thunks: BTreeMap::new(),
            api_to_stub: BTreeMap::new(),
            default_heap_handle: 0,
            next_heap_handle: 0,
            heaps: BTreeMap::new(),
            vm_cursor: 0x4000_0000,
            vm_regions: BTreeMap::new(),
            next_file_handle: 0x100,
            files: BTreeMap::new(),
            virtual_files: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            host_root: None,
            host_fs_mode: HostFsMode::HermeticOnly,
            stdin: Vec::new(),
            stdin_pos: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdio: StdioHooks::default(),
            last_error: ERROR_SUCCESS,
            pid: 1000,
            tid: 1004,
            tls_allocated: [false; MAX_TLS_SLOTS],
            tls_values: [0; MAX_TLS_SLOTS],
            exit_code: None,
        }
    }

    /// Create a new Win32 environment configured with the given [`LinuxUserConfig`] host-FS policy.
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError`] when `config` violates [`crate::HostFsPolicy`] or names an
    /// invalid sysroot directory.
    pub fn with_config(config: &LinuxUserConfig) -> Result<Self, LinuxUserConfigError> {
        let mut env = Self::new();
        env.apply_config(config)?;
        Ok(env)
    }

    /// Validate and apply a host-filesystem confinement [`LinuxUserConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError`] if host FS access is forbidden by sandbox policy or
    /// unsupported on the current target.
    pub fn apply_config(&mut self, config: &LinuxUserConfig) -> Result<(), LinuxUserConfigError> {
        config.validate()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host_root = match &config.host_fs {
                HostFsMode::HermeticOnly => None,
                HostFsMode::SysrootReadOnly(root) => Some(ConfinedRoot::new(root, false)?),
                HostFsMode::SysrootReadWrite(root) => Some(ConfinedRoot::new(root, true)?),
            };
        }
        self.host_fs_mode = config.host_fs.clone();
        Ok(())
    }

    /// Return the active guest filesystem view.
    #[must_use]
    pub const fn host_fs_mode(&self) -> &HostFsMode {
        &self.host_fs_mode
    }

    /// Register an in-memory read-only guest file (accessible on every target including `wasm32`).
    pub fn register_guest_file(&mut self, guest_path: &str, bytes: Vec<u8>) {
        if let Ok(norm) = normalize_win32_guest_path(guest_path) {
            let _prev = self.virtual_files.insert(norm, Arc::new(bytes));
        }
    }

    /// Replace the buffered guest `stdin` bytes and reset the read position to `0`.
    pub fn set_stdin(&mut self, data: Vec<u8>) {
        self.stdin = data;
        self.stdin_pos = 0;
    }

    /// Attach or detach a live sink receiving guest `stdout` writes.
    pub fn set_stdout_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stdout = sink;
    }

    /// Attach or detach a live sink receiving guest `stderr` writes.
    pub fn set_stderr_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stderr = sink;
    }

    /// Attach or detach a live `stdin` source consulted once buffered `stdin` is exhausted.
    pub fn set_stdin_source(&mut self, source: Option<SharedInputSource>) {
        self.stdio.stdin = source;
    }

    /// Borrow captured `stdout` bytes.
    #[must_use]
    pub fn stdout(&self) -> &[u8] {
        &self.stdout
    }

    /// Borrow captured `stderr` bytes.
    #[must_use]
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }

    /// Return the guest exit code if the process exited via `ExitProcess`/`TerminateProcess`/etc.
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }

    /// Return the current Win32 `GetLastError()` code.
    #[must_use]
    pub const fn last_error(&self) -> u32 {
        self.last_error
    }

    /// Return the synthetic `TEB` guest virtual address.
    #[must_use]
    pub const fn teb_addr(&self) -> u64 {
        self.teb_addr
    }

    /// Return the synthetic `PEB` guest virtual address.
    #[must_use]
    pub const fn peb_addr(&self) -> u64 {
        self.peb_addr
    }

    /// Return the mapped main image base address.
    #[must_use]
    pub const fn image_base(&self) -> u64 {
        self.image_base
    }

    pub(crate) fn write_stdout(&mut self, bytes: &[u8]) {
        self.stdout.extend_from_slice(bytes);
        self.stdio.emit(1, bytes);
    }

    pub(crate) fn write_stderr(&mut self, bytes: &[u8]) {
        self.stderr.extend_from_slice(bytes);
        self.stdio.emit(2, bytes);
    }

    pub(crate) fn read_stdin(&mut self, max_len: usize) -> Vec<u8> {
        if self.stdin_pos < self.stdin.len() {
            let avail = self.stdin.len() - self.stdin_pos;
            let take = max_len.min(avail);
            let out = self.stdin[self.stdin_pos..self.stdin_pos + take].to_vec();
            self.stdin_pos += take;
            return out;
        }
        self.stdio.pull_stdin(max_len)
    }

    pub(crate) fn set_last_error(&mut self, mmu: &mut SoftMmu, space: AddressSpaceId, err: u32) {
        self.last_error = err;
        if self.teb_addr != 0 {
            let off = if self.is_64 { 0x68u64 } else { 0x34u64 };
            let _ok = mmu.write_int(
                Address::new(space, self.teb_addr.wrapping_add(off)),
                u128::from(err),
                4,
                Endianness::Little,
            );
        }
    }

    pub(crate) const fn invalid_handle_value(&self) -> u64 {
        if self.is_64 { u64::MAX } else { 0xffff_ffff }
    }

    pub(crate) const fn kernel32_base(&self) -> u64 {
        if self.is_64 {
            SYNTH_KERNEL32_BASE_64
        } else {
            SYNTH_KERNEL32_BASE_32
        }
    }

    pub(crate) const fn ntdll_base(&self) -> u64 {
        if self.is_64 {
            SYNTH_NTDLL_BASE_64
        } else {
            SYNTH_NTDLL_BASE_32
        }
    }

    pub(crate) const fn crt_base(&self) -> u64 {
        if self.is_64 {
            SYNTH_CRT_BASE_64
        } else {
            SYNTH_CRT_BASE_32
        }
    }

    /// Allocate or reuse a synthetic thunk stub in the RX thunk region for `(dll, name)`.
    pub(crate) fn alloc_api_stub(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        dll: &str,
        name: &str,
    ) -> Result<u64, String> {
        let family = normalize_dll_family(dll);
        let key = (family.clone(), name.to_string());
        if let Some(&addr) = self.api_to_stub.get(&key) {
            return Ok(addr);
        }
        let stdcall_bytes = if self.is_64 {
            0
        } else {
            stdcall_arg_bytes(&family, name)
        };
        let addr = self.emit_stub_slot(
            mmu,
            space,
            stdcall_bytes,
            ThunkTarget::Api {
                dll: family,
                name: name.to_string(),
                stdcall_bytes,
            },
        )?;
        let _prev = self.api_to_stub.insert(key, addr);
        Ok(addr)
    }

    /// Emit a single 8-byte `int 0x2e; ret [imm16]` stub into the RX stub region.
    pub(crate) fn emit_stub_slot(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        stdcall_bytes: u16,
        target: ThunkTarget,
    ) -> Result<u64, String> {
        if self.next_stub_index >= MAX_THUNK_STUBS {
            return Err("Win32 IAT thunk stub table exhausted".to_string());
        }
        let addr = self.stub_base + self.next_stub_index * STUB_SLOT_STRIDE;
        let needed_end = addr + STUB_SLOT_STRIDE;
        if needed_end > self.stubs_mapped_end {
            let new_end = align_up(needed_end, PAGE_SIZE as u64);
            let map_len = new_end - self.stubs_mapped_end;
            mmu.map_range(
                Address::new(space, self.stubs_mapped_end),
                map_len,
                PagePerm::RX | PagePerm::INIT,
            )
            .map_err(|e| format!("map Win32 stub page failed: {e}"))?;
            self.stubs_mapped_end = new_end;
        }
        let bytes = if stdcall_bytes == 0 {
            [0xcd, 0x2e, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90]
        } else {
            let [lo, hi] = stdcall_bytes.to_le_bytes();
            [0xcd, 0x2e, 0xc2, lo, hi, 0x90, 0x90, 0x90]
        };
        mmu.write_bytes_raw(Address::new(space, addr), &bytes, true)
            .map_err(|e| format!("write Win32 stub bytes failed: {e}"))?;
        mmu.record_code_space_invalidation(space);
        self.next_stub_index += 1;
        let _prev = self.thunks.insert(addr, target);
        Ok(addr)
    }

    /// Ensure at least `needed` bytes are mapped RW in `heap` and bump-allocate a 16-byte aligned block.
    pub(crate) fn heap_alloc_inner(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        heap_handle: u64,
        size: u64,
        zero: bool,
    ) -> Option<u64> {
        let heap = self.heaps.get_mut(&heap_handle)?;
        if size > MAX_VM_ALLOC_BYTES {
            return None;
        }
        let alloc_size = size.max(1);
        let aligned_len = align_up(alloc_size, 16);
        let ptr = align_up(heap.cursor, 16);
        let end = ptr.checked_add(aligned_len)?;
        if !self.is_64 && end > u64::from(u32::MAX) {
            return None;
        }
        if end > heap.mapped_end {
            let new_end = align_up(end, PAGE_SIZE as u64);
            let map_len = new_end - heap.mapped_end;
            if mmu
                .map_range(
                    Address::new(space, heap.mapped_end),
                    map_len,
                    PagePerm::RW | PagePerm::INIT,
                )
                .is_err()
            {
                return None;
            }
            heap.mapped_end = new_end;
        }
        if zero {
            let mut rem = alloc_size;
            let mut cur = ptr;
            let zeros = [0u8; 4096];
            while rem > 0 {
                let n = (rem as usize).min(zeros.len());
                if mmu
                    .write_bytes(Address::new(space, cur), &zeros[..n])
                    .is_err()
                {
                    return None;
                }
                cur += n as u64;
                rem -= n as u64;
            }
        }
        heap.cursor = end;
        let _prev = heap.blocks.insert(ptr, HeapBlock { size: alloc_size });
        Some(ptr)
    }

    pub(crate) fn heap_free_inner(&mut self, heap_handle: u64, ptr: u64) -> bool {
        let Some(heap) = self.heaps.get_mut(&heap_handle) else {
            return false;
        };
        if ptr == 0 {
            return true;
        }
        heap.blocks.remove(&ptr).is_some()
    }

    pub(crate) fn heap_realloc_inner(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        heap_handle: u64,
        old_ptr: u64,
        new_size: u64,
        zero: bool,
    ) -> Option<u64> {
        if old_ptr == 0 {
            return self.heap_alloc_inner(mmu, space, heap_handle, new_size, zero);
        }
        let old_size = self.heaps.get(&heap_handle)?.blocks.get(&old_ptr)?.size;
        let new_ptr = self.heap_alloc_inner(mmu, space, heap_handle, new_size, zero)?;
        let copy_len = old_size.min(new_size);
        if copy_len > 0 {
            let mut buf = vec![0u8; copy_len as usize];
            if mmu
                .read_bytes(Address::new(space, old_ptr), &mut buf)
                .is_err()
            {
                return None;
            }
            if mmu.write_bytes(Address::new(space, new_ptr), &buf).is_err() {
                return None;
            }
        }
        let _freed = self.heap_free_inner(heap_handle, old_ptr);
        Some(new_ptr)
    }

    fn overlaps_reserved_system_region(&self, start: u64, end: u64) -> bool {
        let stub_start = self.stub_base;
        let stub_end = self
            .stubs_mapped_end
            .max(stub_start.saturating_add(0x0010_0000));
        if start < stub_end && end > stub_start {
            return true;
        }
        let meta_start = if self.is_64 {
            peb_teb::WIN64_META_BASE
        } else {
            peb_teb::WIN32_META_BASE
        };
        let meta_end = meta_start.saturating_add(peb_teb::META_REGION_BYTES);
        start < meta_end && end > meta_start
    }

    pub(crate) fn virtual_alloc_inner(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        hint_addr: u64,
        size: u64,
        protect: u32,
    ) -> Option<(u64, u64)> {
        if size == 0 || size > MAX_VM_ALLOC_BYTES {
            return None;
        }
        let len = align_up(size, PAGE_SIZE as u64);
        let perm = win32_protect_to_perm(protect);
        let base = if hint_addr != 0 {
            let aligned = hint_addr & !(PAGE_SIZE as u64 - 1);
            let end = aligned.checked_add(len)?;
            if (!self.is_64 && end > u64::from(u32::MAX))
                || self.overlaps_reserved_system_region(aligned, end)
            {
                return None;
            }
            if mmu.has_any_mapped_in_range(space, aligned, end) {
                // Re-commit / update permissions on an already-reserved range.
                if let Err(_fault) = mmu.protect_range(Address::new(space, aligned), len, perm) {
                    return None;
                }
                let _prev = self
                    .vm_regions
                    .insert(aligned, VirtualRegion { len, protect });
                return Some((aligned, len));
            }
            aligned
        } else {
            self.find_free_vm_range(mmu, space, len)?
        };
        let end = base.checked_add(len)?;
        if self.overlaps_reserved_system_region(base, end) {
            return None;
        }
        if let Err(_fault) = mmu.map_range(Address::new(space, base), len, perm) {
            return None;
        }
        let _prev = self.vm_regions.insert(base, VirtualRegion { len, protect });
        Some((base, len))
    }

    pub(crate) fn find_free_vm_range(
        &mut self,
        mmu: &SoftMmu,
        space: AddressSpaceId,
        len: u64,
    ) -> Option<u64> {
        let limit = if self.is_64 {
            0x0000_7FFF_0000_0000u64
        } else {
            0x7000_0000u64
        };
        let mut cand = align_up(self.vm_cursor, 0x1_0000);
        for _ in 0..4_096 {
            let end = cand.checked_add(len)?;
            if end > limit {
                return None;
            }
            if !mmu.has_any_mapped_in_range(space, cand, end) {
                self.vm_cursor = align_up(end, 0x1_0000);
                return Some(cand);
            }
            cand = align_up(end, 0x1_0000);
        }
        None
    }

    pub(crate) fn virtual_free_inner(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        addr: u64,
        size: u64,
    ) -> bool {
        if size > MAX_VM_ALLOC_BYTES {
            return false;
        }
        let aligned = addr & !(PAGE_SIZE as u64 - 1);
        let (len, tracked) = if let Some(reg) = self.vm_regions.get(&aligned).copied() {
            let span = if size == 0 {
                reg.len
            } else {
                align_up(size, PAGE_SIZE as u64).min(reg.len)
            };
            (span, true)
        } else if size > 0 {
            (align_up(size, PAGE_SIZE as u64), false)
        } else {
            return false;
        };
        let Some(end) = aligned.checked_add(len) else {
            return false;
        };
        if len == 0 || self.overlaps_reserved_system_region(aligned, end) {
            return false;
        }
        if mmu.unmap_range(Address::new(space, aligned), len).is_err() {
            return false;
        }
        if tracked {
            let _removed = self.vm_regions.remove(&aligned);
        }
        true
    }

    pub(crate) fn virtual_protect_inner(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        addr: u64,
        size: u64,
        new_protect: u32,
    ) -> Option<u32> {
        if size == 0 || size > MAX_VM_ALLOC_BYTES {
            return None;
        }
        let aligned = addr & !(PAGE_SIZE as u64 - 1);
        let span = size.checked_add(addr - aligned)?;
        let len = align_up(span, PAGE_SIZE as u64);
        let end = aligned.checked_add(len)?;
        if len == 0 || self.overlaps_reserved_system_region(aligned, end) {
            return None;
        }
        let perm = win32_protect_to_perm(new_protect);
        let old = self.vm_regions.get(&aligned).map_or(0x04, |r| r.protect);
        if let Err(_fault) = mmu.protect_range(Address::new(space, aligned), len, perm) {
            return None;
        }
        let _prev = self.vm_regions.insert(
            aligned,
            VirtualRegion {
                len,
                protect: new_protect,
            },
        );
        Some(old)
    }
}

/// Convert Win32 `PAGE_*` protection flags to [`PagePerm`].
#[must_use]
pub(crate) fn win32_protect_to_perm(protect: u32) -> PagePerm {
    match protect & 0xff {
        0x01 => PagePerm::MAP | PagePerm::INIT,
        0x02 => PagePerm::R | PagePerm::INIT,
        0x04 | 0x08 => PagePerm::RW | PagePerm::INIT,
        0x10 => PagePerm::MAP | PagePerm::EXEC | PagePerm::INIT,
        0x20 => PagePerm::RX | PagePerm::INIT,
        0x40 | 0x80 => PagePerm::RWX | PagePerm::INIT,
        _ => PagePerm::RW | PagePerm::INIT,
    }
}

/// Normalize a Windows DLL import name into a canonical dispatcher family.
#[must_use]
pub(crate) fn normalize_dll_family(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let stem = lower.strip_suffix(".dll").unwrap_or(&lower);
    if stem == "kernel32" || stem == "kernelbase" || stem.starts_with("api-ms-win-core-") {
        "kernel32".to_string()
    } else if stem == "ntdll" {
        "ntdll".to_string()
    } else if stem == "ucrtbase"
        || stem == "msvcrt"
        || stem.starts_with("vcruntime")
        || stem.starts_with("msvcr")
        || stem.starts_with("api-ms-win-crt-")
    {
        "crt".to_string()
    } else {
        stem.to_string()
    }
}

/// Return the stdcall stack-cleanup byte count for PE32 (`x86`) imports (`0` for cdecl).
#[must_use]
pub(crate) fn stdcall_arg_bytes(family: &str, name: &str) -> u16 {
    if family == "crt" {
        return 0;
    }
    let nargs: u16 = match name {
        "GetCommandLineA"
        | "GetCommandLineW"
        | "GetEnvironmentStringsA"
        | "GetEnvironmentStringsW"
        | "GetProcessHeap"
        | "GetCurrentProcessId"
        | "GetCurrentThreadId"
        | "GetCurrentProcess"
        | "GetLastError"
        | "IsDebuggerPresent"
        | "TlsAlloc" => 0,
        "GetStdHandle"
        | "CloseHandle"
        | "FreeEnvironmentStringsA"
        | "FreeEnvironmentStringsW"
        | "HeapDestroy"
        | "GetModuleHandleA"
        | "GetModuleHandleW"
        | "GetSystemTimeAsFileTime"
        | "QueryPerformanceCounter"
        | "QueryPerformanceFrequency"
        | "SetLastError"
        | "ExitProcess"
        | "TlsGetValue"
        | "TlsFree"
        | "NtClose"
        | "ZwClose"
        | "RtlExitUserProcess" => 1,
        "GetFileSizeEx" | "GetProcAddress" | "TerminateProcess" | "TlsSetValue"
        | "NtTerminateProcess" | "ZwTerminateProcess" => 2,
        "HeapCreate" | "HeapAlloc" | "HeapFree" | "VirtualFree" | "RtlAllocateHeap"
        | "RtlFreeHeap" => 3,
        "HeapReAlloc"
        | "VirtualAlloc"
        | "VirtualProtect"
        | "NtFreeVirtualMemory"
        | "ZwFreeVirtualMemory"
        | "RtlReAllocateHeap" => 4,
        "SetFilePointerEx"
        | "WriteFile"
        | "WriteConsoleA"
        | "WriteConsoleW"
        | "ReadFile"
        | "NtProtectVirtualMemory"
        | "ZwProtectVirtualMemory" => 5,
        "NtAllocateVirtualMemory" | "ZwAllocateVirtualMemory" => 6,
        "CreateFileA" | "CreateFileW" => 7,
        "NtWriteFile" | "ZwWriteFile" | "NtReadFile" | "ZwReadFile" => 9,
        _ => 0,
    };
    nargs * 4
}

/// Normalize a guest Win32 path into a jailed POSIX-like `/...` path.
///
/// Rejects UNC paths, Win32 device namespaces (`\\?\`, `\\.\`, `\??\`), NUL bytes, embedded
/// drive/ADS colons, and `..` traversal escaping above the confined root.
pub(crate) fn normalize_win32_guest_path(raw: &str) -> Result<String, u32> {
    if raw.is_empty() || raw.contains('\0') {
        return Err(ERROR_INVALID_NAME);
    }
    if raw.starts_with("\\\\") || raw.starts_with("//") || raw.starts_with("\\??\\") {
        return Err(ERROR_ACCESS_DENIED);
    }
    let bytes = raw.as_bytes();
    let rest = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        &raw[2..]
    } else {
        raw
    };
    if rest.contains(':') {
        return Err(ERROR_INVALID_NAME);
    }
    let mut stack: Vec<&str> = Vec::new();
    for comp in rest.split(['\\', '/']) {
        match comp {
            "" | "." => {}
            ".." => {
                if stack.pop().is_none() {
                    return Err(ERROR_ACCESS_DENIED);
                }
            }
            other => stack.push(other),
        }
    }
    let mut out = String::from("/");
    out.push_str(&stack.join("/"));
    Ok(out)
}

/// Read argument `index` under the active Windows calling convention (Win64 fastcall or Win32 stack).
pub(crate) fn read_win_arg(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    index: usize,
) -> Result<u64, EmuExit> {
    let space = isa.default_space;
    if isa.addr_bits >= 64 {
        match index {
            0 => Ok(read_reg_u64(cpu, isa, "RCX")),
            1 => Ok(read_reg_u64(cpu, isa, "RDX")),
            2 => Ok(read_reg_u64(cpu, isa, "R8")),
            3 => Ok(read_reg_u64(cpu, isa, "R9")),
            k => {
                let rsp = read_reg_u64(cpu, isa, "RSP");
                let addr = rsp.wrapping_add(0x28 + ((k - 4) as u64) * 8);
                mmu.read_int(Address::new(space, addr), 8, Endianness::Little)
                    .map(|v| v as u64)
                    .map_err(|f| f.into_emu_exit())
            }
        }
    } else {
        let esp = read_reg_u64(cpu, isa, "ESP");
        let addr = esp.wrapping_add(4 + (index as u64) * 4);
        mmu.read_int(Address::new(space, addr), 4, Endianness::Little)
            .map(|v| v as u64)
            .map_err(|f| f.into_emu_exit())
    }
}

/// Read argument `index` for a direct NT `syscall` (`x86_64`: `R10, RDX, R8, R9, stack`) or
/// `int 0x2e` (`x86`: `[EDX + index*4]`).
pub(crate) fn read_nt_syscall_arg(
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    index: usize,
) -> Result<u64, EmuExit> {
    let space = isa.default_space;
    if isa.addr_bits >= 64 {
        match index {
            0 => Ok(read_reg_u64(cpu, isa, "R10")),
            1 => Ok(read_reg_u64(cpu, isa, "RDX")),
            2 => Ok(read_reg_u64(cpu, isa, "R8")),
            3 => Ok(read_reg_u64(cpu, isa, "R9")),
            k => {
                let rsp = read_reg_u64(cpu, isa, "RSP");
                let addr = rsp.wrapping_add(0x28 + ((k - 4) as u64) * 8);
                mmu.read_int(Address::new(space, addr), 8, Endianness::Little)
                    .map(|v| v as u64)
                    .map_err(|f| f.into_emu_exit())
            }
        }
    } else {
        let edx = read_reg_u64(cpu, isa, "EDX");
        let addr = edx.wrapping_add((index as u64) * 4);
        mmu.read_int(Address::new(space, addr), 4, Endianness::Little)
            .map(|v| v as u64)
            .map_err(|f| f.into_emu_exit())
    }
}

pub(crate) fn read_reg_u64(cpu: &CpuState, isa: &IsaInfo, name: &str) -> u64 {
    cpu.get_reg(isa, name).map_or(0, |v| v as u64)
}

pub(crate) fn write_win_ret(cpu: &mut CpuState, isa: &IsaInfo, val: u64) -> Result<(), EmuExit> {
    let reg = if isa.addr_bits >= 64 { "RAX" } else { "EAX" };
    let v = if isa.addr_bits >= 64 {
        u128::from(val)
    } else {
        u128::from(val as u32)
    };
    cpu.set_reg(isa, reg, v)
        .map_err(|e| EmuExit::HostTrap(format!("write Win32 return `{reg}` failed: {e}")))
}

/// Read a NUL-terminated ASCII/UTF-8 guest string (bounded to `max_len` bytes).
pub(crate) fn read_guest_cstr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
    max_len: usize,
) -> Option<String> {
    if addr == 0 {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..max_len {
        let mut b = [0u8; 1];
        if let Err(_fault) =
            mmu.read_bytes(Address::new(space, addr.checked_add(i as u64)?), &mut b)
        {
            return None;
        }
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
    }
    Some(String::from_utf8_lossy(&out).into_owned())
}

/// Read a NUL-terminated UTF-16LE guest string (bounded to `max_units` `u16` code units).
pub(crate) fn read_guest_utf16(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
    max_units: usize,
) -> Option<String> {
    if addr == 0 {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        let mut b = [0u8; 2];
        let byte_off = (i as u64).checked_mul(2)?;
        if let Err(_fault) =
            mmu.read_bytes(Address::new(space, addr.checked_add(byte_off)?), &mut b)
        {
            return None;
        }
        let u = u16::from_le_bytes(b);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

impl SyscallHandler for Win32UserEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        _nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        if let Some(target) = self.thunks.get(&addr.offset).cloned() {
            return match target {
                ThunkTarget::EntryReturnExit => {
                    let reg = if isa.addr_bits >= 64 { "RAX" } else { "EAX" };
                    let code = read_reg_u64(cpu, isa, reg) as i32;
                    self.exit_code = Some(code);
                    Ok(Some(code))
                }
                ThunkTarget::Api { dll, name, .. } => {
                    let res = match dll.as_str() {
                        "kernel32" => kernel32::dispatch_kernel32(self, cpu, mmu, isa, &name)?,
                        "ntdll" => ntdll::dispatch_ntdll_export(self, cpu, mmu, isa, &name)?,
                        "crt" => crt::dispatch_crt(self, cpu, mmu, isa, &name)?,
                        _ => {
                            return Err(EmuExit::HostTrap(format!(
                                "unimplemented Win32 import `{dll}!{name}` at {:#x}",
                                addr.offset
                            )));
                        }
                    };
                    match res {
                        ApiOutcome::Return(val) => {
                            write_win_ret(cpu, isa, val)?;
                            if matches!(kind, SyscallKind::Swi(_)) {
                                // Skip SLEIGH's synthetic `CallInd(swi_out)` after `INT 0x2e`.
                                cpu.pc = Address::new(addr.space, addr.offset.wrapping_add(2));
                                cpu.sync_pc_to_reg();
                            }
                            Ok(None)
                        }
                        ApiOutcome::Exit(code) => {
                            self.exit_code = Some(code);
                            Ok(Some(code))
                        }
                    }
                }
            };
        }

        // Direct NT `syscall` or `int 0x2e` issued directly by guest code.
        if matches!(kind, SyscallKind::Syscall | SyscallKind::Swi(0x2e)) {
            let ssn_reg = if isa.addr_bits >= 64 { "RAX" } else { "EAX" };
            let ssn = read_reg_u64(cpu, isa, ssn_reg) as u32;
            return match ntdll::dispatch_nt_syscall(self, cpu, mmu, isa, ssn)? {
                ApiOutcome::Return(status) => {
                    write_win_ret(cpu, isa, status)?;
                    if matches!(kind, SyscallKind::Swi(_)) {
                        cpu.pc = Address::new(addr.space, addr.offset.wrapping_add(2));
                        cpu.sync_pc_to_reg();
                    }
                    Ok(None)
                }
                ApiOutcome::Exit(code) => {
                    self.exit_code = Some(code);
                    Ok(Some(code))
                }
            };
        }

        Err(EmuExit::HostTrap(format!(
            "unhandled Win32 trap {kind:?} at {:#x}",
            addr.offset
        )))
    }
}

/// Outcome returned by Win32 / NT / CRT API handlers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ApiOutcome {
    /// Return `val` in `RAX`/`EAX` and resume via the stub's `ret`.
    Return(u64),
    /// Terminate the guest process with the given exit code.
    Exit(i32),
}
