//! Standard DrCov v2 binary coverage trace writer.
//!
//! Format:
//! ```text
//! DRCOV VERSION: 2
//! DRCOV FLAVOR: gondeli
//! Module Table: version 2, count N
//! Columns: id, base, end, entry, path
//!  0, 0x0000000000400000, 0x0000000000402000, 0x0000000000401000, /path/to/binary
//! BB Table: M bbs
//! <M packed 8-byte little-endian (u32 start, u16 size, u16 mod_id) entries>
//! ```

use std::io::{self, Write};

/// DrCov file format version emitted by Gondeli.
pub const DRCOV_VERSION: u32 = 2;

/// DrCov flavor tag emitted by Gondeli.
pub const DRCOV_FLAVOR: &str = "gondeli";

/// Single module entry in a DrCov v2 module table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrCovModule {
    /// Zero-based module identifier referenced by [`DrCovBlock::mod_id`].
    pub id: u16,
    /// Inclusive module base virtual address.
    pub base: u64,
    /// Exclusive module end virtual address.
    pub end: u64,
    /// Module entry-point virtual address.
    pub entry: u64,
    /// Module path label (control line breaks are sanitized on write).
    pub path: String,
}

/// Single basic-block coverage record (`8` bytes little-endian on disk).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrCovBlock {
    /// Byte offset relative to [`DrCovModule::base`].
    pub start: u32,
    /// Block byte length.
    pub size: u16,
    /// Owning module identifier.
    pub mod_id: u16,
}

/// Write a complete DrCov v2 coverage stream to `out`.
pub fn write_drcov_v2<W: Write>(
    modules: &[DrCovModule],
    blocks: &[DrCovBlock],
    out: &mut W,
) -> io::Result<()> {
    writeln!(out, "DRCOV VERSION: {DRCOV_VERSION}")?;
    writeln!(out, "DRCOV FLAVOR: {DRCOV_FLAVOR}")?;
    writeln!(out, "Module Table: version 2, count {}", modules.len())?;
    writeln!(out, "Columns: id, base, end, entry, path")?;
    for m in modules {
        let clean_path: String = m
            .path
            .chars()
            .map(|c| match c {
                '\n' | '\r' | '\0' => '_',
                other => other,
            })
            .collect();
        writeln!(
            out,
            "{:2}, {:#018x}, {:#018x}, {:#018x}, {}",
            m.id, m.base, m.end, m.entry, clean_path
        )?;
    }
    writeln!(out, "BB Table: {} bbs", blocks.len())?;
    for bb in blocks {
        let mut raw = [0u8; 8];
        raw[0..4].copy_from_slice(&bb.start.to_le_bytes());
        raw[4..6].copy_from_slice(&bb.size.to_le_bytes());
        raw[6..8].copy_from_slice(&bb.mod_id.to_le_bytes());
        out.write_all(&raw)?;
    }
    out.flush()
}

/// Convert contiguous executed address ranges `[start, end)` into module-relative [`DrCovBlock`]s.
///
/// Ranges longer than `u16::MAX` are split into `u16::MAX`-byte chunks. Ranges outside all
/// modules or exceeding `u32::MAX` offset from their module base are skipped.
#[must_use]
pub fn blocks_from_ranges(ranges: &[(u64, u64)], modules: &[DrCovModule]) -> Vec<DrCovBlock> {
    let mut out = Vec::with_capacity(ranges.len());
    for &(range_start, range_end) in ranges {
        if range_end <= range_start {
            continue;
        }
        let Some(module) = modules
            .iter()
            .find(|m| range_start >= m.base && range_start < m.end)
        else {
            continue;
        };
        let mut cur = range_start;
        let limit = range_end.min(module.end);
        while cur < limit {
            let rel = cur.saturating_sub(module.base);
            let Ok(rel_u32) = u32::try_from(rel) else {
                break;
            };
            let rem = limit.saturating_sub(cur);
            let chunk = rem.min(u64::from(u16::MAX)) as u16;
            if chunk == 0 {
                break;
            }
            out.push(DrCovBlock {
                start: rel_u32,
                size: chunk,
                mod_id: module.id,
            });
            cur = cur.saturating_add(u64::from(chunk));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_standard_drcov_v2_header_and_packed_bbs() {
        let mods = vec![DrCovModule {
            id: 0,
            base: 0x0040_0000,
            end: 0x0040_2000,
            entry: 0x0040_1000,
            path: "/tmp/a\nb.elf".to_string(),
        }];
        let bbs = vec![
            DrCovBlock {
                start: 0x1000,
                size: 12,
                mod_id: 0,
            },
            DrCovBlock {
                start: 0x1020,
                size: 4,
                mod_id: 0,
            },
        ];
        let mut bytes = Vec::new();
        write_drcov_v2(&mods, &bbs, &mut bytes).unwrap();
        let marker = b"BB Table: 2 bbs\n";
        let pos = bytes
            .windows(marker.len())
            .position(|w| w == marker)
            .expect("BB Table marker present");
        let header = std::str::from_utf8(&bytes[..pos + marker.len()]).unwrap();
        assert!(header.starts_with("DRCOV VERSION: 2\nDRCOV FLAVOR: gondeli\n"));
        assert!(header.contains("Module Table: version 2, count 1\n"));
        assert!(header.contains("/tmp/a_b.elf"));
        assert!(!header.contains("/tmp/a\nb.elf"));

        let body = &bytes[pos + marker.len()..];
        assert_eq!(body.len(), 16);
        assert_eq!(u32::from_le_bytes(body[0..4].try_into().unwrap()), 0x1000);
        assert_eq!(u16::from_le_bytes(body[4..6].try_into().unwrap()), 12);
        assert_eq!(u16::from_le_bytes(body[6..8].try_into().unwrap()), 0);
        assert_eq!(u32::from_le_bytes(body[8..12].try_into().unwrap()), 0x1020);
        assert_eq!(u16::from_le_bytes(body[12..14].try_into().unwrap()), 4);
        assert_eq!(u16::from_le_bytes(body[14..16].try_into().unwrap()), 0);
    }

    #[test]
    fn splits_large_ranges_and_ignores_unmapped() {
        let mods = vec![DrCovModule {
            id: 1,
            base: 0x1000,
            end: 0x20000,
            entry: 0x1000,
            path: "fw.bin".to_string(),
        }];
        let bbs = blocks_from_ranges(&[(0x500, 0x600), (0x1000, 0x1000 + 70_000)], &mods);
        assert_eq!(bbs.len(), 2);
        assert_eq!(bbs[0].start, 0);
        assert_eq!(bbs[0].size, u16::MAX);
        assert_eq!(bbs[0].mod_id, 1);
        assert_eq!(bbs[1].start, u32::from(u16::MAX));
        assert_eq!(bbs[1].size, (70_000 - usize::from(u16::MAX)) as u16);
    }
}
