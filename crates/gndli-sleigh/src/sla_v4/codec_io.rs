//! Bounded little-endian read cursor and write helpers for [`super::codec`].

use crate::error::SleighError;

pub(super) const REC_U32: usize = 4;
pub(super) const REC_U64: usize = 8;

#[inline]
pub(super) fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn put_u32s(out: &mut Vec<u8>, vals: &[u32]) {
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[inline]
pub(super) fn put_len(
    out: &mut Vec<u8>,
    len: usize,
    label: &'static str,
) -> Result<(), SleighError> {
    let n = u32::try_from(len)
        .map_err(|_err| SleighError::Cache(format!("{label} length {len} overflows u32")))?;
    put_u32(out, n);
    Ok(())
}

#[inline]
pub(super) fn put_u32_vec(
    out: &mut Vec<u8>,
    vals: &[u32],
    label: &'static str,
) -> Result<(), SleighError> {
    put_len(out, vals.len(), label)?;
    put_u32s(out, vals);
    Ok(())
}

#[inline]
pub(super) fn words<const W: usize>(bytes: &[u8]) -> [u32; W] {
    let (chunks, rem) = bytes.as_chunks::<REC_U32>();
    debug_assert!(rem.is_empty() && chunks.len() == W);
    let mut out = [0u32; W];
    let mut i = 0usize;
    while i < W {
        out[i] = u32::from_le_bytes(chunks[i]);
        i += 1;
    }
    out
}

/// Zero-copy, overflow-checked cursor over a `.gisa` v3 flat-arena byte slice.
pub(super) struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(super) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(super) fn remaining_slice(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }

    #[inline]
    pub(super) fn take_bytes(
        &mut self,
        len: usize,
        label: &'static str,
    ) -> Result<&'a [u8], SleighError> {
        let Some(end) = self.pos.checked_add(len) else {
            return Err(SleighError::Cache(format!(
                "offset overflow reading {label}"
            )));
        };
        let Some(slice) = self.data.get(self.pos..end) else {
            return Err(SleighError::Cache(format!(
                "truncated .gisa v3 payload reading {label} (need {len}, have {})",
                self.data.len().saturating_sub(self.pos)
            )));
        };
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub(super) fn read_u8(&mut self, label: &'static str) -> Result<u8, SleighError> {
        Ok(self.take_bytes(1, label)?[0])
    }

    #[inline]
    pub(super) fn read_u32(&mut self, label: &'static str) -> Result<u32, SleighError> {
        let b = self.take_bytes(REC_U32, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(super) fn read_u64(&mut self, label: &'static str) -> Result<u64, SleighError> {
        let b = self.take_bytes(REC_U64, label)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn take_chunks<const N: usize>(
        &mut self,
        label: &'static str,
        max_count: u32,
    ) -> Result<&'a [[u8; N]], SleighError> {
        let count = self.read_u32(label)?;
        if count > max_count {
            return Err(SleighError::Cache(format!(
                "cached {label} count {count} exceeds limit {max_count}"
            )));
        }
        let total = (count as usize)
            .checked_mul(N)
            .ok_or_else(|| SleighError::Cache(format!("cached {label} byte length overflow")))?;
        let raw = self.take_bytes(total, label)?;
        let (chunks, rem) = raw.as_chunks::<N>();
        debug_assert!(rem.is_empty());
        Ok(chunks)
    }

    #[inline]
    pub(super) fn read_table<T, const N: usize>(
        &mut self,
        label: &'static str,
        max_count: u32,
        decode: impl FnMut(&[u8; N]) -> T,
    ) -> Result<Vec<T>, SleighError> {
        let chunks = self.take_chunks::<N>(label, max_count)?;
        Ok(chunks.iter().map(decode).collect())
    }

    #[inline]
    pub(super) fn try_read_table<T, const N: usize>(
        &mut self,
        label: &'static str,
        max_count: u32,
        mut decode: impl FnMut(&[u8; N]) -> Result<T, SleighError>,
    ) -> Result<Vec<T>, SleighError> {
        let chunks = self.take_chunks::<N>(label, max_count)?;
        let mut out = Vec::with_capacity(chunks.len());
        for c in chunks {
            out.push(decode(c)?);
        }
        Ok(out)
    }

    #[inline]
    pub(super) fn read_u32_vec(
        &mut self,
        label: &'static str,
        max_count: u32,
    ) -> Result<Vec<u32>, SleighError> {
        self.read_table::<_, REC_U32>(label, max_count, |c| u32::from_le_bytes(*c))
    }
}
