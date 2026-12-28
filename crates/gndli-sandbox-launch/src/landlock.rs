// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust Linux Landlock UAPI definitions and ABI v1–v6 access-right and scope masking.
//!
//! Every handled-access bit, the `handled_access_net` field (ABI v4+), and the `scoped` field
//! (ABI v6+) are dropped gracefully when the running kernel reports an older ABI.

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use crate::policy::AccessMode;

/// Flag passed to `landlock_create_ruleset(NULL, 0, flag)` to query the kernel ABI version.
pub const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1 << 0;

/// Rule type identifying [`LandlockPathBeneathAttr`] in `landlock_add_rule`.
pub const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;

/// Minimum Landlock ABI version supporting filesystem confinement.
pub const LANDLOCK_ABI_V1: u32 = 1;
/// Landlock ABI version introducing `LANDLOCK_ACCESS_FS_REFER`.
pub const LANDLOCK_ABI_V2: u32 = 2;
/// Landlock ABI version introducing `LANDLOCK_ACCESS_FS_TRUNCATE`.
pub const LANDLOCK_ABI_V3: u32 = 3;
/// Landlock ABI version introducing TCP `bind`/`connect` network access rights.
pub const LANDLOCK_ABI_V4: u32 = 4;
/// Landlock ABI version introducing `LANDLOCK_ACCESS_FS_IOCTL_DEV`.
pub const LANDLOCK_ABI_V5: u32 = 5;
/// Landlock ABI version introducing IPC scoping (`landlock_ruleset_attr.scoped`).
pub const LANDLOCK_ABI_V6: u32 = 6;

/// Execute a file (ABI v1).
pub const ACCESS_FS_EXECUTE: u64 = 1 << 0;
/// Open a file with write access (ABI v1).
pub const ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
/// Open a file with read access (ABI v1).
pub const ACCESS_FS_READ_FILE: u64 = 1 << 2;
/// Open a directory or list its content (ABI v1).
pub const ACCESS_FS_READ_DIR: u64 = 1 << 3;
/// Remove an empty directory or rename one (ABI v1).
pub const ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
/// Unlink (or rename) a file (ABI v1).
pub const ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
/// Create (or rename/link) a character device (ABI v1).
pub const ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
/// Create (or rename) a directory (ABI v1).
pub const ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
/// Create (or rename/link) a regular file (ABI v1).
pub const ACCESS_FS_MAKE_REG: u64 = 1 << 8;
/// Create (or rename/link) a UNIX domain socket (ABI v1).
pub const ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
/// Create (or rename/link) a named pipe (ABI v1).
pub const ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
/// Create (or rename/link) a block device (ABI v1).
pub const ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
/// Create (or rename/link) a symbolic link (ABI v1).
pub const ACCESS_FS_MAKE_SYM: u64 = 1 << 12;
/// Link or rename a file from or to a different directory (ABI v2).
pub const ACCESS_FS_REFER: u64 = 1 << 13;
/// Truncate a file with `truncate`, `ftruncate`, `creat`, or `open(O_TRUNC)` (ABI v3).
pub const ACCESS_FS_TRUNCATE: u64 = 1 << 14;
/// Invoke `ioctl` commands on an opened character or block device (ABI v5).
pub const ACCESS_FS_IOCTL_DEV: u64 = 1 << 15;

/// Bind a TCP socket to a local port (ABI v4).
pub const ACCESS_NET_BIND_TCP: u64 = 1 << 0;
/// Connect an active TCP socket to a remote port (ABI v4).
pub const ACCESS_NET_CONNECT_TCP: u64 = 1 << 1;

/// Deny connecting to abstract UNIX sockets created outside the Landlock domain (ABI v6).
pub const LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET: u64 = 1 << 0;
/// Deny sending signals to processes outside the Landlock domain (ABI v6).
pub const LANDLOCK_SCOPE_SIGNAL: u64 = 1 << 1;
/// All IPC scopes enforced on ABI v6+ kernels.
pub const SCOPE_ABI_V6_MASK: u64 = LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL;

/// All filesystem access rights defined in Landlock ABI v1.
const FS_ABI_V1_MASK: u64 = ACCESS_FS_EXECUTE
    | ACCESS_FS_WRITE_FILE
    | ACCESS_FS_READ_FILE
    | ACCESS_FS_READ_DIR
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_CHAR
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_MAKE_SOCK
    | ACCESS_FS_MAKE_FIFO
    | ACCESS_FS_MAKE_BLOCK
    | ACCESS_FS_MAKE_SYM;

/// Filesystem rights valid on non-directory inodes (regular files, devices, FIFOs).
///
/// Passing directory-only rights for a non-directory `parent_fd` causes `landlock_add_rule`
/// to fail with `EINVAL`.
const FS_NON_DIR_MASK: u64 = ACCESS_FS_EXECUTE
    | ACCESS_FS_WRITE_FILE
    | ACCESS_FS_READ_FILE
    | ACCESS_FS_TRUNCATE
    | ACCESS_FS_IOCTL_DEV;

/// Rights granted to `--ro` rules (before ABI and directory masking).
const FS_RO_MASK: u64 = ACCESS_FS_EXECUTE | ACCESS_FS_READ_FILE | ACCESS_FS_READ_DIR;

/// Rights granted to `--rw` rules (before ABI and directory masking).
///
/// Deliberately excludes `EXECUTE`, `MAKE_CHAR`, `MAKE_BLOCK`, `MAKE_SOCK`, `MAKE_FIFO`,
/// `MAKE_SYM`, and `IOCTL_DEV` so writable directories cannot stage executable files,
/// symlinks, sockets, or device nodes.
const FS_RW_MASK: u64 = ACCESS_FS_READ_FILE
    | ACCESS_FS_READ_DIR
    | ACCESS_FS_WRITE_FILE
    | ACCESS_FS_REMOVE_DIR
    | ACCESS_FS_REMOVE_FILE
    | ACCESS_FS_MAKE_DIR
    | ACCESS_FS_MAKE_REG
    | ACCESS_FS_REFER
    | ACCESS_FS_TRUNCATE;

/// Kernel `struct landlock_ruleset_attr` (ABI v1–v6 layout).
///
/// Older kernels receive only the prefix reported by [`ruleset_attr_size`].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LandlockRulesetAttr {
    /// Bitmask of filesystem actions denied by default unless granted by a rule.
    pub handled_access_fs: u64,
    /// Bitmask of network actions denied by default (ABI v4+).
    pub handled_access_net: u64,
    /// Bitmask of IPC scopes restricted to the Landlock domain (ABI v6+).
    pub scoped: u64,
}

/// Kernel `struct landlock_path_beneath_attr` (packed to 12 bytes, no trailing padding).
#[repr(C, packed)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LandlockPathBeneathAttr {
    /// Bitmask of allowed filesystem actions beneath (or on) `parent_fd`.
    pub allowed_access: u64,
    /// File descriptor (opened with `O_PATH | O_CLOEXEC`) identifying the file or directory.
    pub parent_fd: i32,
}

const EXPECTED_PATH_BENEATH_SIZE: usize = size_of::<u64>() + size_of::<i32>();
const _: () = assert!(size_of::<LandlockPathBeneathAttr>() == EXPECTED_PATH_BENEATH_SIZE);
const _: () = assert!(offset_of!(LandlockPathBeneathAttr, parent_fd) == size_of::<u64>());
const _: () = assert!(offset_of!(LandlockRulesetAttr, handled_access_net) == size_of::<u64>());
const _: () = assert!(
    offset_of!(LandlockRulesetAttr, scoped)
        == offset_of!(LandlockRulesetAttr, handled_access_net) + size_of::<u64>()
);
const _: () = assert!(
    size_of::<LandlockRulesetAttr>() == offset_of!(LandlockRulesetAttr, scoped) + size_of::<u64>()
);

/// Compute the `handled_access_fs` bitmask masked to the running kernel's Landlock ABI.
///
/// Returns `0` when `abi == 0`.
#[must_use]
pub const fn handled_fs_for_abi(abi: u32) -> u64 {
    if abi < LANDLOCK_ABI_V1 {
        return 0;
    }
    let mut mask = FS_ABI_V1_MASK;
    if abi >= LANDLOCK_ABI_V2 {
        mask |= ACCESS_FS_REFER;
    }
    if abi >= LANDLOCK_ABI_V3 {
        mask |= ACCESS_FS_TRUNCATE;
    }
    if abi >= LANDLOCK_ABI_V5 {
        mask |= ACCESS_FS_IOCTL_DEV;
    }
    mask
}

/// Compute the `handled_access_net` bitmask for `abi` when `no_net` is requested.
#[must_use]
pub const fn handled_net_for_abi(abi: u32, no_net: bool) -> u64 {
    if no_net && abi >= LANDLOCK_ABI_V4 {
        ACCESS_NET_BIND_TCP | ACCESS_NET_CONNECT_TCP
    } else {
        0
    }
}

/// Compute the `scoped` bitmask for `abi` (`0` before ABI v6).
#[must_use]
pub const fn scoped_for_abi(abi: u32) -> u64 {
    if abi >= LANDLOCK_ABI_V6 {
        SCOPE_ABI_V6_MASK
    } else {
        0
    }
}

/// Build the complete ruleset attribute for `abi`, zeroing fields the kernel does not know.
#[must_use]
pub const fn ruleset_attr_for_abi(abi: u32, no_net: bool) -> LandlockRulesetAttr {
    LandlockRulesetAttr {
        handled_access_fs: handled_fs_for_abi(abi),
        handled_access_net: handled_net_for_abi(abi, no_net),
        scoped: scoped_for_abi(abi),
    }
}

/// Return the `size` argument to pass to `landlock_create_ruleset` for `abi`.
///
/// ABI v1–v3 receive only `handled_access_fs`, v4–v5 add `handled_access_net`, and v6+ receive
/// the full structure including `scoped` (the kernel rejects unknown trailing non-zero bytes).
#[must_use]
pub const fn ruleset_attr_size(abi: u32) -> usize {
    if abi >= LANDLOCK_ABI_V6 {
        size_of::<LandlockRulesetAttr>()
    } else if abi >= LANDLOCK_ABI_V4 {
        offset_of!(LandlockRulesetAttr, scoped)
    } else {
        offset_of!(LandlockRulesetAttr, handled_access_net)
    }
}

/// Compute the `allowed_access` bitmask for a single `path_beneath` rule.
#[must_use]
pub const fn allowed_fs_for_rule(mode: AccessMode, is_dir: bool, abi: u32) -> u64 {
    let base = match mode {
        AccessMode::ReadOnly => FS_RO_MASK,
        AccessMode::ReadWrite => FS_RW_MASK,
    };
    let scoped = if is_dir { base } else { base & FS_NON_DIR_MASK };
    scoped & handled_fs_for_abi(abi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_masking_progresses_monotonically_v1_through_v5() {
        assert_eq!(handled_fs_for_abi(0), 0);
        let v1 = handled_fs_for_abi(1);
        let v2 = handled_fs_for_abi(2);
        let v3 = handled_fs_for_abi(3);
        let v4 = handled_fs_for_abi(4);
        let v5 = handled_fs_for_abi(5);
        let v9 = handled_fs_for_abi(9);

        assert_eq!(v1 & ACCESS_FS_REFER, 0);
        assert_eq!(v2, v1 | ACCESS_FS_REFER);
        assert_eq!(v3, v2 | ACCESS_FS_TRUNCATE);
        assert_eq!(v4, v3);
        assert_eq!(v5, v4 | ACCESS_FS_IOCTL_DEV);
        assert_eq!(v9, v5);

        assert_eq!(handled_net_for_abi(3, true), 0);
        assert_eq!(handled_net_for_abi(4, false), 0);
        assert_eq!(
            handled_net_for_abi(4, true),
            ACCESS_NET_BIND_TCP | ACCESS_NET_CONNECT_TCP
        );
        assert_eq!(ruleset_attr_size(1), size_of::<u64>());
        assert_eq!(ruleset_attr_size(3), size_of::<u64>());
        assert_eq!(
            ruleset_attr_size(4),
            offset_of!(LandlockRulesetAttr, scoped)
        );
        assert_eq!(
            ruleset_attr_size(5),
            offset_of!(LandlockRulesetAttr, scoped)
        );
        assert_eq!(ruleset_attr_size(6), size_of::<LandlockRulesetAttr>());
        assert_eq!(ruleset_attr_size(9), size_of::<LandlockRulesetAttr>());
    }

    #[test]
    fn scopes_only_on_abi_v6_and_downgrade_drops_unknown_fields() {
        for abi in 0..LANDLOCK_ABI_V6 {
            assert_eq!(scoped_for_abi(abi), 0);
            assert_eq!(ruleset_attr_for_abi(abi, true).scoped, 0);
        }
        let v6 = ruleset_attr_for_abi(LANDLOCK_ABI_V6, true);
        assert_eq!(
            v6.scoped,
            LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL
        );
        assert_eq!(v6.handled_access_fs, handled_fs_for_abi(LANDLOCK_ABI_V5));
        assert_eq!(
            v6.handled_access_net,
            ACCESS_NET_BIND_TCP | ACCESS_NET_CONNECT_TCP
        );
        let v3 = ruleset_attr_for_abi(LANDLOCK_ABI_V3, true);
        assert_eq!(v3.handled_access_net, 0);
        assert_eq!(v3.handled_access_fs & ACCESS_FS_IOCTL_DEV, 0);
        let v5_no_net = ruleset_attr_for_abi(LANDLOCK_ABI_V5, false);
        assert_eq!(v5_no_net.handled_access_net, 0);
        assert_eq!(v5_no_net.scoped, 0);
    }

    #[test]
    fn rule_rights_separate_files_dirs_and_exclude_exec_on_rw() {
        let ro_file = allowed_fs_for_rule(AccessMode::ReadOnly, false, 5);
        assert_eq!(ro_file, ACCESS_FS_EXECUTE | ACCESS_FS_READ_FILE);

        let ro_dir = allowed_fs_for_rule(AccessMode::ReadOnly, true, 5);
        assert_eq!(
            ro_dir,
            ACCESS_FS_EXECUTE | ACCESS_FS_READ_FILE | ACCESS_FS_READ_DIR
        );

        let rw_file_v1 = allowed_fs_for_rule(AccessMode::ReadWrite, false, 1);
        assert_eq!(rw_file_v1, ACCESS_FS_READ_FILE | ACCESS_FS_WRITE_FILE);

        let rw_file_v5 = allowed_fs_for_rule(AccessMode::ReadWrite, false, 5);
        assert_eq!(
            rw_file_v5,
            ACCESS_FS_READ_FILE | ACCESS_FS_WRITE_FILE | ACCESS_FS_TRUNCATE
        );

        let rw_dir_v5 = allowed_fs_for_rule(AccessMode::ReadWrite, true, 5);
        assert_eq!(rw_dir_v5 & ACCESS_FS_EXECUTE, 0);
        assert_eq!(rw_dir_v5 & ACCESS_FS_MAKE_CHAR, 0);
        assert_eq!(rw_dir_v5 & ACCESS_FS_MAKE_BLOCK, 0);
        assert_eq!(rw_dir_v5 & ACCESS_FS_MAKE_SOCK, 0);
        assert_eq!(rw_dir_v5 & ACCESS_FS_MAKE_SYM, 0);
        assert_eq!(rw_dir_v5 & ACCESS_FS_IOCTL_DEV, 0);
        assert_ne!(rw_dir_v5 & ACCESS_FS_MAKE_REG, 0);
        assert_ne!(rw_dir_v5 & ACCESS_FS_REFER, 0);
        assert_ne!(rw_dir_v5 & ACCESS_FS_TRUNCATE, 0);
    }
}
