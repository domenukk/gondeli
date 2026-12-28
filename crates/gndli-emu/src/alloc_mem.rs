//! Extended fast `mem*`/`str*` guest helpers (`strnlen`, `strncmp`, `strncpy`, `memchr`,
//! `strchr`, `bzero`) complementing the 7 helpers in [`crate::alloc_dropin`] (13 total, `G29`).
//!
//! All helpers operate on whole readable pages when safe and fall back to single-byte checked
//! reads near sub-page redzones, bounded strictly by [`MAX_FAST_MEM_OP`].

use gndli_core::{Address, AddressSpaceId};

use crate::alloc_dropin::{MAX_FAST_MEM_OP, guest_memcpy, guest_memset};
use crate::error::{MemAccessFault, MemFaultKind};
use crate::mem::{PAGE_MASK, PAGE_SHIFT, PAGE_SIZE, SoftMmu};

/// Fast guest `strnlen(s, maxlen)` bounded by [`MAX_FAST_MEM_OP`].
pub fn guest_strnlen(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    s: u64,
    maxlen: u64,
) -> Result<u64, MemAccessFault> {
    let cap = maxlen.min(MAX_FAST_MEM_OP);
    let mut len = 0u64;
    while len < cap {
        let cur = s.checked_add(len).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, s),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let off = (cur & PAGE_MASK) as usize;
        let rem = (cap - len) as usize;
        if let Some(page) = mmu.fast_page_read(space, cur >> PAGE_SHIFT) {
            let take = rem.min(PAGE_SIZE - off);
            if let Some(pos) = page.data[off..off + take].iter().position(|&b| b == 0) {
                return Ok(len + pos as u64);
            }
            len += take as u64;
        } else {
            let mut b = [0u8; 1];
            mmu.read_bytes(Address::new(space, cur), &mut b)?;
            if b[0] == 0 {
                return Ok(len);
            }
            len += 1;
        }
    }
    Ok(len)
}

/// Fast guest `strncmp(a, b, n)` bounded by [`MAX_FAST_MEM_OP`].
pub fn guest_strncmp(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    a: u64,
    b: u64,
    n: u64,
) -> Result<i32, MemAccessFault> {
    if n == 0 || a == b {
        return Ok(0);
    }
    let cap = n.min(MAX_FAST_MEM_OP);
    let mut off = 0u64;
    while off < cap {
        let ca = a.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, a),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let cb = b.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, b),
            kind: MemFaultKind::AddressOverflow,
        })?;
        if let (Some(pa), Some(pb)) = (
            mmu.fast_page_read(space, ca >> PAGE_SHIFT),
            mmu.fast_page_read(space, cb >> PAGE_SHIFT),
        ) {
            let oa = (ca & PAGE_MASK) as usize;
            let ob = (cb & PAGE_MASK) as usize;
            let span = ((cap - off) as usize)
                .min(PAGE_SIZE - oa)
                .min(PAGE_SIZE - ob);
            for i in 0..span {
                let x = pa.data[oa + i];
                let y = pb.data[ob + i];
                if x != y {
                    return Ok(i32::from(x) - i32::from(y));
                }
                if x == 0 {
                    return Ok(0);
                }
            }
            off += span as u64;
        } else {
            let mut x = [0u8; 1];
            let mut y = [0u8; 1];
            mmu.read_bytes(Address::new(space, ca), &mut x)?;
            mmu.read_bytes(Address::new(space, cb), &mut y)?;
            if x[0] != y[0] {
                return Ok(i32::from(x[0]) - i32::from(y[0]));
            }
            if x[0] == 0 {
                return Ok(0);
            }
            off += 1;
        }
    }
    Ok(0)
}

/// Fast guest `strncpy(dst, src, n)` (pads remaining bytes with `0`), returning `dst`.
pub fn guest_strncpy(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    src: u64,
    n: u64,
) -> Result<u64, MemAccessFault> {
    if n == 0 {
        return Ok(dst);
    }
    if n > MAX_FAST_MEM_OP {
        return Err(MemAccessFault::Fault {
            addr: Address::new(space, dst),
            kind: MemFaultKind::InvalidSize,
        });
    }
    let slen = guest_strnlen(mmu, space, src, n)?;
    if slen > 0 {
        let _d = guest_memcpy(mmu, space, dst, src, slen)?;
    }
    if slen < n {
        let _d = guest_memset(mmu, space, dst + slen, 0, n - slen)?;
    }
    Ok(dst)
}

/// Fast guest `memchr(s, needle, n)` returning the address of the first matching byte or `0`.
pub fn guest_memchr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    s: u64,
    needle: u8,
    n: u64,
) -> Result<u64, MemAccessFault> {
    if n == 0 {
        return Ok(0);
    }
    if n > MAX_FAST_MEM_OP {
        return Err(MemAccessFault::Fault {
            addr: Address::new(space, s),
            kind: MemFaultKind::InvalidSize,
        });
    }
    let mut off = 0u64;
    while off < n {
        let cur = s.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, s),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let po = (cur & PAGE_MASK) as usize;
        let rem = (n - off) as usize;
        if let Some(page) = mmu.fast_page_read(space, cur >> PAGE_SHIFT) {
            let take = rem.min(PAGE_SIZE - po);
            if let Some(pos) = page.data[po..po + take].iter().position(|&b| b == needle) {
                return Ok(cur + pos as u64);
            }
            off += take as u64;
        } else {
            let mut b = [0u8; 1];
            mmu.read_bytes(Address::new(space, cur), &mut b)?;
            if b[0] == needle {
                return Ok(cur);
            }
            off += 1;
        }
    }
    Ok(0)
}

/// Fast guest `strchr(s, needle)` returning the address of `needle` (including NUL) or `0`.
pub fn guest_strchr(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    s: u64,
    needle: u8,
) -> Result<u64, MemAccessFault> {
    let mut off = 0u64;
    while off < MAX_FAST_MEM_OP {
        let cur = s.checked_add(off).ok_or(MemAccessFault::Fault {
            addr: Address::new(space, s),
            kind: MemFaultKind::AddressOverflow,
        })?;
        let po = (cur & PAGE_MASK) as usize;
        if let Some(page) = mmu.fast_page_read(space, cur >> PAGE_SHIFT) {
            for (i, &b) in page.data[po..].iter().enumerate() {
                if b == needle {
                    return Ok(cur + i as u64);
                }
                if b == 0 {
                    return Ok(0);
                }
            }
            off += (PAGE_SIZE - po) as u64;
        } else {
            let mut b = [0u8; 1];
            mmu.read_bytes(Address::new(space, cur), &mut b)?;
            if b[0] == needle {
                return Ok(cur);
            }
            if b[0] == 0 {
                return Ok(0);
            }
            off += 1;
        }
    }
    Err(MemAccessFault::Fault {
        addr: Address::new(space, s),
        kind: MemFaultKind::AddressOverflow,
    })
}

/// Fast guest `bzero(dst, n)` (zero-fills `n` bytes).
pub fn guest_bzero(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    dst: u64,
    n: u64,
) -> Result<(), MemAccessFault> {
    let _d = guest_memset(mmu, space, dst, 0, n)?;
    Ok(())
}
