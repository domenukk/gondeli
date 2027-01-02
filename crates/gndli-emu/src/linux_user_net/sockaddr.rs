// SPDX-License-Identifier: MIT OR Apache-2.0
//! Guest `struct sockaddr` and `struct msghdr` serialization/deserialization plus `sendmsg`/
//! `recvmsg` handlers for [`crate::linux_user::LinuxUserEnv`].

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user::LinuxUserEnv;
use crate::linux_user_hooks::MockSockAddr;
use crate::mem::SoftMmu;
use crate::state::CpuState;

use super::{
    AF_INET, AF_INET6, AF_UNIX, EAFNOSUPPORT, EBADF, EFAULT, EINVAL, ENOTSOCK, MAX_MSGHDR_IOV,
    MAX_NET_IO_CHUNK, NetStep, SOCKADDR_IN_LEN, SOCKADDR_IN6_LEN, SOCKADDR_UN_HEADER,
    SOCKADDR_UN_MAX_PATH, SockRecvReq, SocketRecvResult,
};

pub(crate) struct GuestMsgHdr {
    pub name_ptr: u64,
    pub name_len: u32,
    pub iov_ptr: u64,
    pub iovlen: usize,
}

impl LinuxUserEnv {
    pub(crate) fn sys_sendmsg(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        ptr_sz: usize,
        endian: Endianness,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let hdr = match read_msghdr(mmu, space, ptr_sz, endian, args[1]) {
            Ok(h) => h,
            Err(e) => return Ok(NetStep::Return(e)),
        };
        let dest = if hdr.name_ptr != 0 && hdr.name_len > 0 {
            match read_guest_sockaddr(mmu, space, endian, hdr.name_ptr, u64::from(hdr.name_len)) {
                Ok(a) => Some(a),
                Err(e) => return Ok(NetStep::Return(e)),
            }
        } else {
            None
        };
        let mut payload = Vec::new();
        let entry_sz = (ptr_sz * 2) as u64;
        for i in 0..hdr.iovlen.min(MAX_MSGHDR_IOV) {
            let base_at = hdr.iov_ptr.wrapping_add(i as u64 * entry_sz);
            let Ok(ptr) = mmu.read_int(Address::new(space, base_at), ptr_sz, endian) else {
                return Ok(NetStep::Return(EFAULT));
            };
            let Ok(len) = mmu.read_int(
                Address::new(space, base_at.wrapping_add(ptr_sz as u64)),
                ptr_sz,
                endian,
            ) else {
                return Ok(NetStep::Return(EFAULT));
            };
            let avail = MAX_NET_IO_CHUNK.saturating_sub(payload.len());
            let take = (len as usize).min(avail);
            if take == 0 {
                continue;
            }
            let start = payload.len();
            payload.resize(start + take, 0);
            if mmu
                .read_bytes(Address::new(space, ptr as u64), &mut payload[start..])
                .is_err()
            {
                return Ok(NetStep::Return(EFAULT));
            }
        }
        self.socket_send_bytes(fd, &payload, dest, args[2])
    }

    pub(crate) fn sys_recvmsg(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let space = isa.default_space;
        let ptr_sz = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;
        let hdr = match read_msghdr(mmu, space, ptr_sz, endian, args[1]) {
            Ok(h) => h,
            Err(e) => return Ok(NetStep::Return(e)),
        };
        let mut iovs: Vec<(u64, usize)> = Vec::new();
        let mut total_cap = 0usize;
        let entry_sz = (ptr_sz * 2) as u64;
        for i in 0..hdr.iovlen.min(MAX_MSGHDR_IOV) {
            let base_at = hdr.iov_ptr.wrapping_add(i as u64 * entry_sz);
            let Ok(ptr) = mmu.read_int(Address::new(space, base_at), ptr_sz, endian) else {
                return Ok(NetStep::Return(EFAULT));
            };
            let Ok(len) = mmu.read_int(
                Address::new(space, base_at.wrapping_add(ptr_sz as u64)),
                ptr_sz,
                endian,
            ) else {
                return Ok(NetStep::Return(EFAULT));
            };
            let take = (len as usize).min(MAX_NET_IO_CHUNK.saturating_sub(total_cap));
            iovs.push((ptr as u64, take));
            total_cap = total_cap.saturating_add(take);
        }
        match self.socket_recv_bytes(
            cpu,
            mmu,
            isa,
            SockRecvReq {
                insn_addr,
                fd,
                max_len: total_cap,
                flags: args[2],
            },
        )? {
            SocketRecvResult::Switched => Ok(NetStep::Switched),
            SocketRecvResult::Err(e) => Ok(NetStep::Return(e)),
            SocketRecvResult::Data(bytes, peer) => {
                let mut off = 0usize;
                for (ptr, cap) in iovs {
                    if off >= bytes.len() {
                        break;
                    }
                    let take = cap.min(bytes.len() - off);
                    if take > 0
                        && mmu
                            .write_bytes(Address::new(space, ptr), &bytes[off..off + take])
                            .is_err()
                    {
                        return Ok(NetStep::Return(EFAULT));
                    }
                    off += take;
                }
                if hdr.name_ptr != 0
                    && hdr.name_len > 0
                    && let Some(ref addr) = peer
                {
                    let encoded = encode_guest_sockaddr(addr, endian);
                    let copy_len = encoded.len().min(hdr.name_len as usize);
                    if mmu
                        .write_bytes(Address::new(space, hdr.name_ptr), &encoded[..copy_len])
                        .is_err()
                    {
                        return Ok(NetStep::Return(EFAULT));
                    }
                    let namelen_off = ptr_sz as u64;
                    if mmu
                        .write_int(
                            Address::new(space, args[1].wrapping_add(namelen_off)),
                            u128::from(encoded.len() as u32),
                            4,
                            endian,
                        )
                        .is_err()
                    {
                        return Ok(NetStep::Return(EFAULT));
                    }
                }
                Ok(NetStep::Return(bytes.len() as i64))
            }
        }
    }
}

pub(crate) fn read_msghdr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    ptr_sz: usize,
    endian: Endianness,
    addr: u64,
) -> Result<GuestMsgHdr, i64> {
    if addr == 0 {
        return Err(EFAULT);
    }
    let name_ptr = mmu
        .read_int(Address::new(space, addr), ptr_sz, endian)
        .map_err(|_fault| EFAULT)? as u64;
    let name_len = mmu
        .read_int(
            Address::new(space, addr.wrapping_add(ptr_sz as u64)),
            4,
            endian,
        )
        .map_err(|_fault| EFAULT)? as u32;
    let iov_off = if ptr_sz <= 4 { 8u64 } else { 16u64 };
    let iov_ptr = mmu
        .read_int(
            Address::new(space, addr.wrapping_add(iov_off)),
            ptr_sz,
            endian,
        )
        .map_err(|_fault| EFAULT)? as u64;
    let iovlen = mmu
        .read_int(
            Address::new(space, addr.wrapping_add(iov_off + ptr_sz as u64)),
            ptr_sz,
            endian,
        )
        .map_err(|_fault| EFAULT)? as usize;
    Ok(GuestMsgHdr {
        name_ptr,
        name_len,
        iov_ptr,
        iovlen,
    })
}

/// Parse a guest `struct sockaddr` into [`MockSockAddr`].
pub(crate) fn read_guest_sockaddr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    addr_ptr: u64,
    addr_len: u64,
) -> Result<MockSockAddr, i64> {
    if addr_ptr == 0 {
        return Err(EFAULT);
    }
    let len = usize::try_from(addr_len).map_err(|_err| EINVAL)?;
    if !(2..=256).contains(&len) {
        return Err(EINVAL);
    }
    let mut raw = vec![0u8; len];
    mmu.read_bytes(Address::new(space, addr_ptr), &mut raw)
        .map_err(|_fault| EFAULT)?;
    let family = match endian {
        Endianness::Little => u16::from_le_bytes([raw[0], raw[1]]),
        Endianness::Big => u16::from_be_bytes([raw[0], raw[1]]),
    };
    match u32::from(family) {
        AF_INET => {
            if len < SOCKADDR_IN_LEN {
                return Err(EINVAL);
            }
            let port = u16::from_be_bytes([raw[2], raw[3]]);
            let ip = [raw[4], raw[5], raw[6], raw[7]];
            Ok(MockSockAddr::Ipv4 { ip, port })
        }
        AF_INET6 => {
            if len < SOCKADDR_IN6_LEN {
                return Err(EINVAL);
            }
            let port = u16::from_be_bytes([raw[2], raw[3]]);
            let mut ip = [0u8; 16];
            ip.copy_from_slice(&raw[8..24]);
            Ok(MockSockAddr::Ipv6 { ip, port })
        }
        AF_UNIX => {
            let sun_path =
                &raw[SOCKADDR_UN_HEADER..len.min(SOCKADDR_UN_HEADER + SOCKADDR_UN_MAX_PATH)];
            let path = if sun_path.first() == Some(&0) {
                let tail = &sun_path[1..];
                let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
                format!("@{}", String::from_utf8_lossy(&tail[..end]))
            } else {
                let end = sun_path
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(sun_path.len());
                String::from_utf8_lossy(&sun_path[..end]).into_owned()
            };
            Ok(MockSockAddr::Unix { path })
        }
        _ => Err(EAFNOSUPPORT),
    }
}

/// Encode [`MockSockAddr`] as Linux `struct sockaddr` bytes.
pub(crate) fn encode_guest_sockaddr(addr: &MockSockAddr, endian: Endianness) -> Vec<u8> {
    let put_family = |fam: u16| match endian {
        Endianness::Little => fam.to_le_bytes(),
        Endianness::Big => fam.to_be_bytes(),
    };
    match addr {
        MockSockAddr::Ipv4 { ip, port } => {
            let mut out = vec![0u8; SOCKADDR_IN_LEN];
            out[0..2].copy_from_slice(&put_family(AF_INET as u16));
            out[2..4].copy_from_slice(&port.to_be_bytes());
            out[4..8].copy_from_slice(ip);
            out
        }
        MockSockAddr::Ipv6 { ip, port } => {
            let mut out = vec![0u8; SOCKADDR_IN6_LEN];
            out[0..2].copy_from_slice(&put_family(AF_INET6 as u16));
            out[2..4].copy_from_slice(&port.to_be_bytes());
            out[8..24].copy_from_slice(ip);
            out
        }
        MockSockAddr::Unix { path } => {
            let mut out = Vec::with_capacity(SOCKADDR_UN_HEADER + path.len() + 1);
            out.extend_from_slice(&put_family(AF_UNIX as u16));
            if let Some(abstract_name) = path.strip_prefix('@') {
                out.push(0);
                let bytes = abstract_name.as_bytes();
                let n = bytes.len().min(SOCKADDR_UN_MAX_PATH - 1);
                out.extend_from_slice(&bytes[..n]);
            } else {
                let bytes = path.as_bytes();
                let n = bytes.len().min(SOCKADDR_UN_MAX_PATH - 1);
                out.extend_from_slice(&bytes[..n]);
                out.push(0);
            }
            out
        }
        MockSockAddr::Unspecified => vec![0u8; 2],
    }
}

/// Write an encoded `struct sockaddr` and update `*addrlen_ptr`.
pub(crate) fn write_guest_sockaddr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    endian: Endianness,
    addr_ptr: u64,
    addrlen_ptr: u64,
    addr: &MockSockAddr,
) -> Result<(), i64> {
    if addr_ptr == 0 || addrlen_ptr == 0 {
        return Err(EFAULT);
    }
    let cap_raw = mmu
        .read_int(Address::new(space, addrlen_ptr), 4, endian)
        .map_err(|_fault| EFAULT)? as i32;
    if cap_raw < 0 {
        return Err(EINVAL);
    }
    let encoded = encode_guest_sockaddr(addr, endian);
    let copy_len = encoded.len().min(cap_raw as usize);
    if copy_len > 0 {
        mmu.write_bytes(Address::new(space, addr_ptr), &encoded[..copy_len])
            .map_err(|_fault| EFAULT)?;
    }
    mmu.write_int(
        Address::new(space, addrlen_ptr),
        u128::from(encoded.len() as u32),
        4,
        endian,
    )
    .map_err(|_fault| EFAULT)?;
    Ok(())
}
