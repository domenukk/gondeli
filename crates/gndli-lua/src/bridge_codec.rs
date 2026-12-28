// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic bounds-checked little-endian framing helpers for `gndli-lua` snapshots.

use crate::runtime::LuaError;

/// Minimal bounds-checked little-endian cursor for deterministic `gndli-lua` snapshot framing.
pub(crate) struct SnapReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SnapReader<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn read_exact(&mut self, len: usize, label: &str) -> Result<&'a [u8], LuaError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| LuaError::InvalidConfig(format!("snapshot {label} length overflow")))?;
        if end > self.data.len() {
            return Err(LuaError::InvalidConfig(format!(
                "truncated snapshot while reading {label}"
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    pub(crate) fn read_u8(&mut self, label: &str) -> Result<u8, LuaError> {
        Ok(self.read_exact(1, label)?[0])
    }

    pub(crate) fn read_u32(&mut self, label: &str) -> Result<u32, LuaError> {
        let b = self.read_exact(4, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_u64(&mut self, label: &str) -> Result<u64, LuaError> {
        let b = self.read_exact(8, label)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub(crate) fn read_string(&mut self, max_len: usize, label: &str) -> Result<String, LuaError> {
        let len = self.read_u32(label)? as usize;
        if len > max_len {
            return Err(LuaError::InvalidConfig(format!(
                "snapshot {label} length {len} exceeds limit {max_len}"
            )));
        }
        let raw = self.read_exact(len, label)?;
        String::from_utf8(raw.to_vec())
            .map_err(|err| LuaError::InvalidConfig(format!("invalid UTF-8 in {label}: {err}")))
    }

    pub(crate) fn read_optional_bytes(
        &mut self,
        max_len: usize,
        label: &str,
    ) -> Result<Option<Vec<u8>>, LuaError> {
        match self.read_u8(label)? {
            0 => Ok(None),
            1 => {
                let len = self.read_u32(label)? as usize;
                if len > max_len {
                    return Err(LuaError::InvalidConfig(format!(
                        "snapshot {label} length {len} exceeds limit {max_len}"
                    )));
                }
                Ok(Some(self.read_exact(len, label)?.to_vec()))
            }
            tag => Err(LuaError::InvalidConfig(format!(
                "invalid optional-bytes tag {tag} for {label}"
            ))),
        }
    }

    pub(crate) fn finish(self) -> Result<(), LuaError> {
        if self.pos != self.data.len() {
            return Err(LuaError::InvalidConfig(
                "trailing bytes in snapshot payload".to_string(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn write_len_prefixed_str(
    out: &mut Vec<u8>,
    value: &str,
    label: &str,
) -> Result<(), LuaError> {
    let len = u32::try_from(value.len())
        .map_err(|err| LuaError::InvalidConfig(format!("snapshot {label} too large: {err}")))?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(value.as_bytes());
    Ok(())
}

pub(crate) fn write_optional_bytes(
    out: &mut Vec<u8>,
    value: Option<&[u8]>,
    label: &str,
) -> Result<(), LuaError> {
    match value {
        None => out.push(0),
        Some(bytes) => {
            let len = u32::try_from(bytes.len()).map_err(|err| {
                LuaError::InvalidConfig(format!("snapshot {label} too large: {err}"))
            })?;
            out.push(1);
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(bytes);
        }
    }
    Ok(())
}
