// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unified guest file-descriptor allocation, `dup`/`dup2`/`dup3`, `fcntl`, `FD_CLOEXEC`,
//! `O_NONBLOCK`, `FIONREAD`, and `max_fds` enforcement for [`LinuxUserEnv`].

use crate::linux_user::{EBADF, EINVAL, LinuxUserEnv};
use crate::linux_user_fs::{GuestFile, NodeData};
use crate::linux_user_special_fds::SpecialFd;
use crate::linux_user_vfs::DevKind;

const EMFILE: i64 = -24;

// Linux `fcntl` command constants (identical across x86-64, AArch64, RISC-V 64, ARM32).
const F_DUPFD: u64 = 0;
const F_GETFD: u64 = 1;
const F_SETFD: u64 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const F_DUPFD_CLOEXEC: u64 = 1030;
const F_SETPIPE_SZ: u64 = 1031;
const F_GETPIPE_SZ: u64 = 1032;
const F_ADD_SEALS: u64 = 1033;
const F_GET_SEALS: u64 = 1034;

const FD_CLOEXEC: u64 = 1;
const O_RDONLY: i64 = 0;
const O_WRONLY: i64 = 1;
const O_RDWR: i64 = 2;
const O_APPEND: i64 = 0x400;
const O_NONBLOCK: i64 = 0x800;
const O_CLOEXEC: u64 = 0x8_0000;
const DEFAULT_PIPE_BUF_SZ: i64 = 65_536;

/// Which default stdio stream a duplicated stdio FD still points at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StdioStream {
    Stdin,
    Stdout,
    Stderr,
}

impl LinuxUserEnv {
    /// Return `true` when `fd` is still attached to one of the three default stdio streams
    /// (`0`, `1`, `2`) and has not been closed or replaced by another descriptor.
    pub(crate) fn stdio_is_open(&self, fd: i32) -> bool {
        if self.stdio_aliases.contains_key(&fd) {
            return true;
        }
        if (0..=2).contains(&fd) && self.stdio_open[fd as usize] && !self.is_non_stdio_fd(fd) {
            return true;
        }
        false
    }

    /// Resolve which default stdio stream `fd` maps to, if any (taking `dup`/`dup2` overrides
    /// into account).
    pub(crate) fn stdio_stream_of(&self, fd: i32) -> Option<StdioStream> {
        if let Some(&stream) = self.stdio_aliases.get(&fd) {
            return Some(stream);
        }
        if (0..=2).contains(&fd) && self.stdio_open[fd as usize] && !self.is_non_stdio_fd(fd) {
            return Some(match fd {
                0 => StdioStream::Stdin,
                1 => StdioStream::Stdout,
                _ => StdioStream::Stderr,
            });
        }
        None
    }

    fn is_non_stdio_fd(&self, fd: i32) -> bool {
        self.fs.files.contains_key(&fd)
            || self.procs.pipe_ends.contains_key(&fd)
            || self.net.is_socket_fd(fd)
            || self.net.epolls.contains_key(&fd)
            || self.special_fds.fds.contains_key(&fd)
    }

    /// Return `true` when `fd` refers to any currently open guest file descriptor.
    pub(crate) fn is_valid_fd(&self, fd: i32) -> bool {
        if fd < 0 {
            return false;
        }
        self.is_non_stdio_fd(fd) || self.stdio_is_open(fd)
    }

    /// Count all currently open descriptors across every FD table (for `max_fds` enforcement).
    pub(crate) fn active_fd_count(&self) -> usize {
        let mut count = self.fs.files.len()
            + self.procs.pipe_ends.len()
            + self.net.open_socket_and_epoll_count()
            + self.special_fds.fds.len()
            + self.stdio_aliases.len();
        for fd in 0..3i32 {
            if self.stdio_open[fd as usize]
                && !self.is_non_stdio_fd(fd)
                && !self.stdio_aliases.contains_key(&fd)
            {
                count += 1;
            }
        }
        count
    }

    /// Allocate the lowest available descriptor `>= min_fd` respecting `limits.max_fds`.
    pub(crate) fn alloc_fd_from(&mut self, min_fd: i32) -> Option<i32> {
        let max_fds = self.limits.max_fds;
        if self.active_fd_count() >= max_fds {
            return None;
        }
        let start = min_fd.max(0);
        let ceiling = i32::try_from(max_fds).unwrap_or(i32::MAX);
        for cand in start..ceiling {
            if !self.is_valid_fd(cand) {
                if cand >= self.next_fd {
                    self.next_fd = cand.saturating_add(1);
                }
                return Some(cand);
            }
        }
        None
    }

    /// Allocate a fresh descriptor (`>= 3` preferred, reusing closed slots if needed) under `max_fds`.
    pub(crate) fn alloc_fd_number(&mut self) -> Option<i32> {
        if let Some(fd) = self.alloc_fd_from(3) {
            return Some(fd);
        }
        self.alloc_fd_from(0)
    }

    /// Allocate a second distinct descriptor (for `pipe`/`socketpair`) skipping `already`.
    pub(crate) fn alloc_fd_number_skipping(&mut self, already: i32) -> Option<i32> {
        let max_fds = self.limits.max_fds;
        // Reserve one slot for `already` which has not been inserted into tables yet.
        if self.active_fd_count().saturating_add(1) >= max_fds {
            return None;
        }
        let ceiling = i32::try_from(max_fds).unwrap_or(i32::MAX);
        for cand in 3..ceiling {
            if cand != already && !self.is_valid_fd(cand) {
                return Some(cand);
            }
        }
        (0..3.min(ceiling)).find(|&cand| cand != already && !self.is_valid_fd(cand))
    }

    pub(crate) fn set_fd_cloexec(&mut self, fd: i32, enabled: bool) {
        if enabled {
            let _ins = self.fd_cloexec.insert(fd);
        } else {
            let _rem = self.fd_cloexec.remove(&fd);
        }
    }

    pub(crate) fn is_fd_cloexec(&self, fd: i32) -> bool {
        self.fd_cloexec.contains(&fd)
    }

    pub(crate) fn set_fd_nonblock(&mut self, fd: i32, enabled: bool) {
        if enabled {
            let _ins = self.fd_nonblock.insert(fd);
        } else {
            let _rem = self.fd_nonblock.remove(&fd);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.net.host.contains_fd(fd) {
            self.net.host.set_nonblocking(fd, enabled);
        }
    }

    pub(crate) fn is_fd_nonblock(&self, fd: i32) -> bool {
        self.fd_nonblock.contains(&fd)
    }

    /// Close descriptor `fd` across all tables (returns `0` on success, `EBADF` if not open).
    pub(crate) fn close_fd_full(&mut self, fd: i32) -> i64 {
        if !self.is_valid_fd(fd) {
            return EBADF;
        }
        let _c = self.fd_cloexec.remove(&fd);
        let _n = self.fd_nonblock.remove(&fd);
        let _a = self.stdio_aliases.remove(&fd);
        let _f = self.fs.files.remove(&fd);
        let _p = self.pipe_fds.remove(&fd);
        self.procs.close_pipe_fd(fd);
        let _net = self.net.close_fd(fd);
        let _ep = self.epoll_fds.remove(&fd);
        let mut released_memfd = 0usize;
        self.special_fds.close_fd(fd, &mut |n| {
            released_memfd = released_memfd.saturating_add(n);
        });
        if released_memfd > 0 {
            self.release_vfs_quota(released_memfd);
        }
        if (0..=2).contains(&fd) {
            self.stdio_open[fd as usize] = false;
        }
        0
    }

    /// Close every descriptor marked `FD_CLOEXEC` during `execve`/`execveat`.
    pub(crate) fn close_cloexec_fds(&mut self) {
        let to_close: Vec<i32> = self.fd_cloexec.iter().copied().collect();
        for fd in to_close {
            let _r = self.close_fd_full(fd);
        }
    }

    /// Close all pipes/sockets held by an exiting cooperative process so peer readers observe EOF.
    pub(crate) fn close_all_fds_for_exit(&mut self) {
        let pipe_fds: Vec<i32> = self.procs.pipe_ends.keys().copied().collect();
        for fd in pipe_fds {
            self.procs.close_pipe_fd(fd);
        }
        let sock_fds: Vec<i32> = self.net.mock.sockets.keys().copied().collect();
        for fd in sock_fds {
            let _c = self.net.close_fd(fd);
        }
    }

    /// Unified `dup`, `dup2`, `dup3`, `F_DUPFD`, and `F_DUPFD_CLOEXEC` across every descriptor kind.
    pub(crate) fn sys_dup_any(
        &mut self,
        old_fd: i32,
        target: Option<i32>,
        min_fd: i32,
        cloexec: bool,
        allow_same: bool,
    ) -> i64 {
        if !self.is_valid_fd(old_fd) {
            return EBADF;
        }
        let new_fd = match target {
            None => match self.alloc_fd_from(min_fd) {
                Some(fd) => fd,
                None => return EMFILE,
            },
            Some(dst) if dst < 0 => return EBADF,
            Some(dst) if (dst as usize) >= self.limits.max_fds => return EBADF,
            Some(dst) if dst == old_fd => {
                return if allow_same { i64::from(dst) } else { EINVAL };
            }
            Some(dst) => {
                if self.is_valid_fd(dst) {
                    let _closed = self.close_fd_full(dst);
                } else if self.active_fd_count() >= self.limits.max_fds {
                    return EMFILE;
                }
                dst
            }
        };

        if let Some(file) = self.fs.files.get(&old_fd).cloned() {
            let _prev = self.fs.files.insert(new_fd, file);
        } else if self.procs.dup_pipe_fd(old_fd, new_fd) {
            let _p = self.pipe_fds.insert(new_fd);
        } else if self.net.dup_fd(old_fd, new_fd) {
            if self.epoll_fds.contains(&old_fd) {
                let _e = self.epoll_fds.insert(new_fd);
            }
        } else if let Some(sfd) = self.special_fds.fds.get(&old_fd).cloned() {
            let _prev = self.special_fds.fds.insert(new_fd, sfd);
        } else if let Some(stream) = self.stdio_stream_of(old_fd) {
            let _prev = self.stdio_aliases.insert(new_fd, stream);
        } else {
            return EBADF;
        }

        if (0..=2).contains(&new_fd) {
            // `new_fd` now points to the duplicated target instead of default stdio.
            self.stdio_open[new_fd as usize] = false;
        }
        if self.is_fd_nonblock(old_fd) {
            self.set_fd_nonblock(new_fd, true);
        }
        self.set_fd_cloexec(new_fd, cloexec);
        i64::from(new_fd)
    }

    /// Full `fcntl(fd, cmd, arg)` implementation.
    pub(crate) fn sys_fcntl_full(&mut self, fd: i32, cmd: u64, arg: u64) -> i64 {
        if !self.is_valid_fd(fd) {
            return EBADF;
        }
        match cmd {
            F_DUPFD => self.sys_dup_any(fd, None, (arg as i32).max(0), false, true),
            F_DUPFD_CLOEXEC => self.sys_dup_any(fd, None, (arg as i32).max(0), true, true),
            F_GETFD => i64::from(self.is_fd_cloexec(fd)),
            F_SETFD => {
                self.set_fd_cloexec(fd, (arg & FD_CLOEXEC) != 0);
                0
            }
            F_GETFL => {
                let mut flags = if let Some(file) = self.fs.files.get(&fd) {
                    let mut fl = match (file.readable, file.writable) {
                        (true, true) => O_RDWR,
                        (false, true) => O_WRONLY,
                        _ => O_RDONLY,
                    };
                    if file.append {
                        fl |= O_APPEND;
                    }
                    fl
                } else if let Some(stream) = self.stdio_stream_of(fd) {
                    match stream {
                        StdioStream::Stdin => O_RDONLY,
                        StdioStream::Stdout | StdioStream::Stderr => O_WRONLY,
                    }
                } else if self.procs.has_write_pipe(fd) {
                    O_WRONLY
                } else if self.procs.pipe_ends.contains_key(&fd) {
                    O_RDONLY
                } else {
                    O_RDWR
                };
                if self.is_fd_nonblock(fd) {
                    flags |= O_NONBLOCK;
                }
                flags
            }
            F_SETFL => {
                let nb = (arg as i64 & O_NONBLOCK) != 0;
                self.set_fd_nonblock(fd, nb);
                if let Some(file) = self.fs.files.get_mut(&fd) {
                    file.append = (arg as i64 & O_APPEND) != 0;
                }
                0
            }
            F_GETPIPE_SZ => {
                if self.procs.pipe_ends.contains_key(&fd) {
                    DEFAULT_PIPE_BUF_SZ
                } else {
                    EINVAL
                }
            }
            F_SETPIPE_SZ => {
                if self.procs.pipe_ends.contains_key(&fd) {
                    (arg as i64).clamp(4096, 4 * 1024 * 1024)
                } else {
                    EINVAL
                }
            }
            F_ADD_SEALS => self.memfd_fcntl_seals(fd, true, arg),
            F_GET_SEALS => self.memfd_fcntl_seals(fd, false, arg),
            _ => 0,
        }
    }

    /// Return `true` when `fd` represents a TTY (stdio `0..=2` not redirected to a non-TTY, or `/dev/tty`).
    pub(crate) fn is_tty_fd(&self, fd: i32) -> bool {
        if self.stdio_stream_of(fd).is_some() {
            return true;
        }
        matches!(
            self.fs.files.get(&fd),
            Some(GuestFile {
                data: NodeData::CharDev(DevKind::Tty),
                ..
            })
        )
    }

    /// Return immediately readable byte count for `FIONREAD`.
    pub(crate) fn fd_readable_bytes(&self, fd: i32) -> usize {
        if let Some(n) = self.net.mock.readable_bytes(fd) {
            return n;
        }
        if let Some(n) = self.procs.pipe_readable_bytes(fd) {
            return n;
        }
        if let Some(file) = self.fs.files.get(&fd) {
            return match &file.data {
                NodeData::File(data) => data.len().saturating_sub(file.pos as usize),
                NodeData::Dir(_) | NodeData::CharDev(_) => 0,
            };
        }
        if let Some(sfd) = self.special_fds.fds.get(&fd) {
            return match sfd {
                SpecialFd::Event(ev) => {
                    if ev.counter > 0 {
                        8
                    } else {
                        0
                    }
                }
                SpecialFd::Timer(_) => 8,
                SpecialFd::Signal(sig) => sig.pending.len().saturating_mul(128),
                SpecialFd::MemFd(h) => self
                    .special_fds
                    .memfds
                    .get(&h.id)
                    .map_or(0, |b| b.data.len().saturating_sub(h.pos as usize)),
            };
        }
        if matches!(self.stdio_stream_of(fd), Some(StdioStream::Stdin)) {
            return self.stdin.len().saturating_sub(self.stdin_pos);
        }
        0
    }

    /// Check `O_CLOEXEC` flag for `dup3`.
    pub(crate) fn sys_dup3(&mut self, old_fd: i32, new_fd: i32, flags: u64) -> i64 {
        if flags & !O_CLOEXEC != 0 {
            return EINVAL;
        }
        self.sys_dup_any(old_fd, Some(new_fd), 0, (flags & O_CLOEXEC) != 0, false)
    }

    /// Charge `delta` bytes against the active `CowVfs` / `max_vfs_bytes` quota (for `memfd`).
    pub(crate) fn charge_vfs_quota(&mut self, delta: usize) -> Result<(), i64> {
        if let Some(ref mut vfs) = self.fs.cow_vfs {
            vfs.reserve_quota(delta)
        } else {
            let next = self.standalone_vfs_bytes.checked_add(delta).ok_or(-28i64)?;
            if next > self.limits.max_vfs_bytes {
                return Err(-28i64);
            }
            self.standalone_vfs_bytes = next;
            Ok(())
        }
    }

    /// Release `delta` bytes back to the active `CowVfs` / `max_vfs_bytes` quota.
    pub(crate) fn release_vfs_quota(&mut self, delta: usize) {
        if let Some(ref mut vfs) = self.fs.cow_vfs {
            vfs.release_quota(delta);
        } else {
            self.standalone_vfs_bytes = self.standalone_vfs_bytes.saturating_sub(delta);
        }
    }
}
