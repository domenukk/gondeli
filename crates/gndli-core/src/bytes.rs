//! Canonical bounds-checked endian byte helpers and saturating alignment arithmetic.
//!
//! All slice readers and writers return `None` when `offset` + width would overflow
//! or exceed `bytes.len()`, preventing panics on untrusted binary inputs.

/// Read a little-endian `u16` at `offset` within `bytes`.
#[must_use]
pub fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = bytes.get(offset..end)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

/// Read a little-endian `u32` at `offset` within `bytes`.
#[must_use]
pub fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Read a little-endian `u64` at `offset` within `bytes`.
#[must_use]
pub fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Read a big-endian `u16` at `offset` within `bytes`.
#[must_use]
pub fn read_u16_be(bytes: &[u8], offset: usize) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let slice = bytes.get(offset..end)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

/// Read a big-endian `u32` at `offset` within `bytes`.
#[must_use]
pub fn read_u32_be(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Read a big-endian `u64` at `offset` within `bytes`.
#[must_use]
pub fn read_u64_be(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    Some(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

/// Write a little-endian `u16` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u16_le(bytes: &mut [u8], offset: usize, value: u16) -> Option<()> {
    let end = offset.checked_add(2)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_le_bytes());
    Some(())
}

/// Write a little-endian `u32` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u32_le(bytes: &mut [u8], offset: usize, value: u32) -> Option<()> {
    let end = offset.checked_add(4)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_le_bytes());
    Some(())
}

/// Write a little-endian `u64` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u64_le(bytes: &mut [u8], offset: usize, value: u64) -> Option<()> {
    let end = offset.checked_add(8)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_le_bytes());
    Some(())
}

/// Write a big-endian `u16` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u16_be(bytes: &mut [u8], offset: usize, value: u16) -> Option<()> {
    let end = offset.checked_add(2)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_be_bytes());
    Some(())
}

/// Write a big-endian `u32` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u32_be(bytes: &mut [u8], offset: usize, value: u32) -> Option<()> {
    let end = offset.checked_add(4)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_be_bytes());
    Some(())
}

/// Write a big-endian `u64` at `offset` within `bytes`, returning `None` if out of bounds.
pub fn write_u64_be(bytes: &mut [u8], offset: usize, value: u64) -> Option<()> {
    let end = offset.checked_add(8)?;
    bytes
        .get_mut(offset..end)?
        .copy_from_slice(&value.to_be_bytes());
    Some(())
}

/// Round `val` up to the next multiple of `align`, saturating at `u64::MAX`.
///
/// When `align <= 1`, returns `val` unchanged without panicking.
#[must_use]
pub const fn align_up_saturating(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_write_roundtrip_and_bounds() {
        let mut buf = [0u8; 10];
        assert_eq!(write_u16_le(&mut buf, 1, 0x1234), Some(()));
        assert_eq!(read_u16_le(&buf, 1), Some(0x1234));
        assert_eq!(read_u16_be(&buf, 1), Some(0x3412));

        assert_eq!(write_u32_be(&mut buf, 2, 0x89ab_cdef), Some(()));
        assert_eq!(read_u32_be(&buf, 2), Some(0x89ab_cdef));
        assert_eq!(read_u32_le(&buf, 2), Some(0xefcd_ab89));

        assert_eq!(write_u32_le(&mut buf, 2, 0x0102_0304), Some(()));
        assert_eq!(read_u32_le(&buf, 2), Some(0x0102_0304));

        assert_eq!(write_u16_be(&mut buf, 0, 0xaabb), Some(()));
        assert_eq!(read_u16_be(&buf, 0), Some(0xaabb));

        assert_eq!(write_u64_le(&mut buf, 2, 0x0123_4567_89ab_cdef), Some(()));
        assert_eq!(read_u64_le(&buf, 2), Some(0x0123_4567_89ab_cdef));

        assert_eq!(write_u64_be(&mut buf, 2, 0xfedc_ba98_7654_3210), Some(()));
        assert_eq!(read_u64_be(&buf, 2), Some(0xfedc_ba98_7654_3210));

        assert_eq!(read_u16_le(&buf, 9), None);
        assert_eq!(read_u32_le(&buf, usize::MAX), None);
        assert_eq!(read_u64_be(&buf, 3), None);
        assert_eq!(write_u64_le(&mut buf, 3, 1), None);
        assert_eq!(write_u16_be(&mut buf, usize::MAX, 1), None);
    }

    #[test]
    fn align_up_saturating_edge_cases() {
        assert_eq!(align_up_saturating(7, 0), 7);
        assert_eq!(align_up_saturating(7, 1), 7);
        assert_eq!(align_up_saturating(0, 4096), 0);
        assert_eq!(align_up_saturating(1, 4096), 4096);
        assert_eq!(align_up_saturating(4096, 4096), 4096);
        assert_eq!(align_up_saturating(10, 6), 12);
        assert_eq!(align_up_saturating(u64::MAX, 16), u64::MAX);
        assert_eq!(align_up_saturating(u64::MAX - 3, 16), u64::MAX);
    }
}
