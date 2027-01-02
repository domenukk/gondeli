// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable Linux TTY `termios` / `winsize` / foreground process group and generic file
//! descriptor `ioctl` handling (`TCGETS`, `TCSETS*`, `TIOCGWINSZ`, `TIOCSWINSZ`, `TIOCGPGRP`,
//! `TIOCSPGRP`, `FIONREAD`, `FIONBIO`, `FIOCLEX`, `FIONCLEX`) for [`crate::linux_user::LinuxUserEnv`].

use gndli_core::{Address, AddressSpaceId, Endianness};

use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv};
use crate::mem::SoftMmu;

/// Linux `ENOTTY` negated errno.
const ENOTTY: i64 = -25;

// Standard Linux asm-generic / x86 / ARM / AArch64 / RISC-V TTY ioctl request numbers.
/// `TCGETS` — read `struct termios`.
pub(crate) const IOCTL_TCGETS: u64 = 0x5401;
/// `TCSETS` — write `struct termios` immediately.
pub(crate) const IOCTL_TCSETS: u64 = 0x5402;
/// `TCSETSW` — drain and write `struct termios`.
pub(crate) const IOCTL_TCSETSW: u64 = 0x5403;
/// `TCSETSF` — flush and write `struct termios`.
pub(crate) const IOCTL_TCSETSF: u64 = 0x5404;
/// `TIOCGPGRP` — get foreground process group ID.
pub(crate) const IOCTL_TIOCGPGRP: u64 = 0x540F;
/// `TIOCSPGRP` — set foreground process group ID.
pub(crate) const IOCTL_TIOCSPGRP: u64 = 0x5410;
/// `TIOCGWINSZ` — get terminal window dimensions.
pub(crate) const IOCTL_TIOCGWINSZ: u64 = 0x5413;
/// `TIOCSWINSZ` — set terminal window dimensions.
pub(crate) const IOCTL_TIOCSWINSZ: u64 = 0x5414;
/// `FIONREAD` — query bytes immediately available for reading.
pub(crate) const IOCTL_FIONREAD: u64 = 0x541B;
/// `FIONBIO` — toggle non-blocking I/O (`O_NONBLOCK`).
pub(crate) const IOCTL_FIONBIO: u64 = 0x5421;
/// `FIONCLEX` — clear `FD_CLOEXEC`.
pub(crate) const IOCTL_FIONCLEX: u64 = 0x5450;
/// `FIOCLEX` — set `FD_CLOEXEC`.
pub(crate) const IOCTL_FIOCLEX: u64 = 0x5451;
/// `TCGETS2` — read extended `struct termios2` (44 bytes).
pub(crate) const IOCTL_TCGETS2: u64 = 0x802C_542A;
/// `TCSETS2` — write extended `struct termios2`.
pub(crate) const IOCTL_TCSETS2: u64 = 0x402C_542B;
/// `TCSETSW2` — drain and write `struct termios2`.
pub(crate) const IOCTL_TCSETSW2: u64 = 0x402C_542C;
/// `TCSETSF2` — flush and write `struct termios2`.
pub(crate) const IOCTL_TCSETSF2: u64 = 0x402C_542D;

/// `NCCS` control-character array length on x86-64/AArch64/RISC-V/ARM Linux.
const NCCS: usize = 19;
/// Byte size of Linux `struct termios` (`4*4 + 1 + 19 = 36` bytes).
const TERMIOS_SIZE: usize = 36;
/// Byte size of Linux `struct termios2` (`36 + 8 = 44` bytes).
const TERMIOS2_SIZE: usize = 44;
/// Byte size of Linux `struct winsize` (`4 * u16 = 8` bytes).
const WINSIZE_SIZE: usize = 8;

/// Default cooked-mode `c_iflag` (`ICRNL | IXON`).
const DEFAULT_IFLAG: u32 = 0x0500;
/// Default cooked-mode `c_oflag` (`OPOST | ONLCR`).
const DEFAULT_OFLAG: u32 = 0x0005;
/// Default cooked-mode `c_cflag` (`B38400 | CS8 | CREAD`).
const DEFAULT_CFLAG: u32 = 0x00BF;
/// Default cooked-mode `c_lflag` (`ISIG | ICANON | ECHO | ECHOE | ECHOK | IEXTEN`).
const DEFAULT_LFLAG: u32 = 0x8A3B;
/// Default line speed (`B38400`).
const DEFAULT_SPEED: u32 = 38_400;
/// Default terminal height in rows.
const DEFAULT_ROWS: u16 = 24;
/// Default terminal width in columns.
const DEFAULT_COLS: u16 = 80;

/// Linux `struct termios` / `struct termios2` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TermiosState {
    pub c_iflag: u32,
    pub c_oflag: u32,
    pub c_cflag: u32,
    pub c_lflag: u32,
    pub c_line: u8,
    pub c_cc: [u8; NCCS],
    pub c_ispeed: u32,
    pub c_ospeed: u32,
}

impl Default for TermiosState {
    fn default() -> Self {
        let mut c_cc = [0u8; NCCS];
        c_cc[0] = 0x03; // VINTR (^C)
        c_cc[1] = 0x1c; // VQUIT (^\)
        c_cc[2] = 0x7f; // VERASE (DEL)
        c_cc[3] = 0x15; // VKILL (^U)
        c_cc[4] = 0x04; // VEOF (^D)
        c_cc[5] = 0x00; // VTIME
        c_cc[6] = 0x01; // VMIN
        c_cc[8] = 0x11; // VSTART (^Q)
        c_cc[9] = 0x13; // VSTOP (^S)
        c_cc[10] = 0x1a; // VSUSP (^Z)
        c_cc[12] = 0x12; // VREPRINT (^R)
        c_cc[13] = 0x0f; // VDISCARD (^O)
        c_cc[14] = 0x17; // VWERASE (^W)
        c_cc[15] = 0x16; // VLNEXT (^V)
        Self {
            c_iflag: DEFAULT_IFLAG,
            c_oflag: DEFAULT_OFLAG,
            c_cflag: DEFAULT_CFLAG,
            c_lflag: DEFAULT_LFLAG,
            c_line: 0,
            c_cc,
            c_ispeed: DEFAULT_SPEED,
            c_ospeed: DEFAULT_SPEED,
        }
    }
}

/// Linux `struct winsize` state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WinSizeState {
    pub ws_row: u16,
    pub ws_col: u16,
    pub ws_xpixel: u16,
    pub ws_ypixel: u16,
}

impl Default for WinSizeState {
    fn default() -> Self {
        Self {
            ws_row: DEFAULT_ROWS,
            ws_col: DEFAULT_COLS,
            ws_xpixel: 0,
            ws_ypixel: 0,
        }
    }
}

/// Per-environment virtual TTY state backing `stdin`/`stdout`/`stderr` and `/dev/tty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TtyState {
    pub termios: TermiosState,
    pub winsize: WinSizeState,
    pub pgrp: u32,
}

impl TtyState {
    pub fn new(pid: u32) -> Self {
        Self {
            termios: TermiosState::default(),
            winsize: WinSizeState::default(),
            pgrp: pid,
        }
    }
}

fn put_u32(dst: &mut [u8], val: u32, endian: Endianness) {
    let bytes = match endian {
        Endianness::Little => val.to_le_bytes(),
        Endianness::Big => val.to_be_bytes(),
    };
    dst.copy_from_slice(&bytes);
}

fn get_u32(src: &[u8], endian: Endianness) -> u32 {
    let arr = [src[0], src[1], src[2], src[3]];
    match endian {
        Endianness::Little => u32::from_le_bytes(arr),
        Endianness::Big => u32::from_be_bytes(arr),
    }
}

fn put_u16(dst: &mut [u8], val: u16, endian: Endianness) {
    let bytes = match endian {
        Endianness::Little => val.to_le_bytes(),
        Endianness::Big => val.to_be_bytes(),
    };
    dst.copy_from_slice(&bytes);
}

fn get_u16(src: &[u8], endian: Endianness) -> u16 {
    let arr = [src[0], src[1]];
    match endian {
        Endianness::Little => u16::from_le_bytes(arr),
        Endianness::Big => u16::from_be_bytes(arr),
    }
}

fn encode_termios(t: &TermiosState, endian: Endianness, extended: bool) -> Vec<u8> {
    let mut buf = vec![
        0u8;
        if extended {
            TERMIOS2_SIZE
        } else {
            TERMIOS_SIZE
        }
    ];
    put_u32(&mut buf[0..4], t.c_iflag, endian);
    put_u32(&mut buf[4..8], t.c_oflag, endian);
    put_u32(&mut buf[8..12], t.c_cflag, endian);
    put_u32(&mut buf[12..16], t.c_lflag, endian);
    buf[16] = t.c_line;
    buf[17..17 + NCCS].copy_from_slice(&t.c_cc);
    if extended {
        put_u32(&mut buf[36..40], t.c_ispeed, endian);
        put_u32(&mut buf[40..44], t.c_ospeed, endian);
    }
    buf
}

fn decode_termios(
    prev: &TermiosState,
    raw: &[u8],
    endian: Endianness,
    extended: bool,
) -> TermiosState {
    let mut c_cc = [0u8; NCCS];
    c_cc.copy_from_slice(&raw[17..17 + NCCS]);
    TermiosState {
        c_iflag: get_u32(&raw[0..4], endian),
        c_oflag: get_u32(&raw[4..8], endian),
        c_cflag: get_u32(&raw[8..12], endian),
        c_lflag: get_u32(&raw[12..16], endian),
        c_line: raw[16],
        c_cc,
        c_ispeed: if extended {
            get_u32(&raw[36..40], endian)
        } else {
            prev.c_ispeed
        },
        c_ospeed: if extended {
            get_u32(&raw[40..44], endian)
        } else {
            prev.c_ospeed
        },
    }
}

impl LinuxUserEnv {
    /// Handle `ioctl(fd, req, arg)` for TTY descriptors and generic FD controls.
    pub(crate) fn handle_ioctl(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        fd: i32,
        req: u64,
        arg: u64,
    ) -> i64 {
        if !self.is_valid_fd(fd) {
            return EBADF;
        }
        // Mask request to 32 bits (Linux `unsigned int` ioctl command on 64-bit may be sign-extended).
        let cmd = req & u64::from(u32::MAX);
        match cmd {
            IOCTL_FIOCLEX => {
                self.set_fd_cloexec(fd, true);
                0
            }
            IOCTL_FIONCLEX => {
                self.set_fd_cloexec(fd, false);
                0
            }
            IOCTL_FIONBIO => {
                if arg == 0 {
                    return EFAULT;
                }
                let Ok(val) = mmu.read_int(Address::new(space, arg), 4, endian) else {
                    return EFAULT;
                };
                self.set_fd_nonblock(fd, val != 0);
                0
            }
            IOCTL_FIONREAD => {
                if arg == 0 {
                    return EFAULT;
                }
                let avail = self.fd_readable_bytes(fd).min(i32::MAX as usize) as u32;
                if mmu
                    .write_int(Address::new(space, arg), u128::from(avail), 4, endian)
                    .is_err()
                {
                    EFAULT
                } else {
                    0
                }
            }
            IOCTL_TCGETS | IOCTL_TCGETS2 => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                let raw = encode_termios(&self.tty.termios, endian, cmd == IOCTL_TCGETS2);
                if mmu.write_bytes(Address::new(space, arg), &raw).is_err() {
                    EFAULT
                } else {
                    0
                }
            }
            IOCTL_TCSETS | IOCTL_TCSETSW | IOCTL_TCSETSF | IOCTL_TCSETS2 | IOCTL_TCSETSW2
            | IOCTL_TCSETSF2 => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                let extended = matches!(cmd, IOCTL_TCSETS2 | IOCTL_TCSETSW2 | IOCTL_TCSETSF2);
                let mut raw = vec![
                    0u8;
                    if extended {
                        TERMIOS2_SIZE
                    } else {
                        TERMIOS_SIZE
                    }
                ];
                if mmu.read_bytes(Address::new(space, arg), &mut raw).is_err() {
                    return EFAULT;
                }
                self.tty.termios = decode_termios(&self.tty.termios, &raw, endian, extended);
                0
            }
            IOCTL_TIOCGWINSZ => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                let mut buf = [0u8; WINSIZE_SIZE];
                put_u16(&mut buf[0..2], self.tty.winsize.ws_row, endian);
                put_u16(&mut buf[2..4], self.tty.winsize.ws_col, endian);
                put_u16(&mut buf[4..6], self.tty.winsize.ws_xpixel, endian);
                put_u16(&mut buf[6..8], self.tty.winsize.ws_ypixel, endian);
                if mmu.write_bytes(Address::new(space, arg), &buf).is_err() {
                    EFAULT
                } else {
                    0
                }
            }
            IOCTL_TIOCSWINSZ => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                let mut buf = [0u8; WINSIZE_SIZE];
                if mmu.read_bytes(Address::new(space, arg), &mut buf).is_err() {
                    return EFAULT;
                }
                self.tty.winsize = WinSizeState {
                    ws_row: get_u16(&buf[0..2], endian),
                    ws_col: get_u16(&buf[2..4], endian),
                    ws_xpixel: get_u16(&buf[4..6], endian),
                    ws_ypixel: get_u16(&buf[6..8], endian),
                };
                0
            }
            IOCTL_TIOCGPGRP => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                if mmu
                    .write_int(
                        Address::new(space, arg),
                        u128::from(self.tty.pgrp),
                        4,
                        endian,
                    )
                    .is_err()
                {
                    EFAULT
                } else {
                    0
                }
            }
            IOCTL_TIOCSPGRP => {
                if !self.is_tty_fd(fd) {
                    return ENOTTY;
                }
                if arg == 0 {
                    return EFAULT;
                }
                let Ok(pgid) = mmu.read_int(Address::new(space, arg), 4, endian) else {
                    return EFAULT;
                };
                let pgid_i32 = pgid as i32;
                if pgid_i32 <= 0 {
                    return EINVAL;
                }
                self.tty.pgrp = pgid_i32 as u32;
                0
            }
            _ => ENOTTY,
        }
    }
}
