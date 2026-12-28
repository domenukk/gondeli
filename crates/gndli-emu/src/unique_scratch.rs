//! Sparse, byte-addressed, generation-tagged per-instruction `unique` scratch store for Tier-0.
//!
//! Ghidra `.sla` v4 specifications emit static temporaries scattered below `unique_base`
//! (typically hundreds of KiB to several MiB) while synthetic `hot_isa` temporaries start at
//! `unique_base`. Storing raw `u64` offsets in 16-byte generation-tagged lines avoids both
//! aliasing via `saturating_sub(unique_base)` and multi-megabyte flat allocations, while keeping
//! [`UniqueScratch::clear`] strictly `O(1)` and empty [`Clone`] (used by snapshots) zero-alloc.

/// Log2 byte width of one sparse Tier-0 `unique` cache line (`16` bytes, matching SSE/SLEIGH slot alignment).
const UNIQUE_LINE_SHIFT: u32 = 4;

/// Byte width of one sparse Tier-0 `unique` cache line.
const UNIQUE_LINE_BYTES: usize = 1 << UNIQUE_LINE_SHIFT;

/// Bitmask extracting the byte offset inside a [`UniqueLine`].
const UNIQUE_LINE_MASK: u64 = (UNIQUE_LINE_BYTES - 1) as u64;

/// Initial slot count (`64 * 32 B = 2 KiB`, power of two, `<= 32` active lines at 50% load).
const INITIAL_UNIQUE_LINES: usize = 64;

/// Maximum slot count retained across [`UniqueScratch::clear`] (`4096 * 32 B = 128 KiB`).
const MAX_RETAINED_UNIQUE_LINES: usize = 4096;

/// 64-bit Fibonacci hashing multiplier for line-index distribution.
const UNIQUE_HASH_MULT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Empty/stale generation sentinel for [`UniqueLine`].
const EMPTY_UNIQUE_GENERATION: u64 = 0;

/// First live generation tag assigned to [`UniqueScratch`].
const INITIAL_UNIQUE_GENERATION: u64 = 1;

/// One 32-byte-aligned generation-tagged line inside [`UniqueScratch`].
///
/// Fits entirely inside a single 64-byte hardware cache line so tag check and payload access
/// require one cache-line touch.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
struct UniqueLine {
    generation: u64,
    line_idx: u64,
    data: [u8; UNIQUE_LINE_BYTES],
}

impl UniqueLine {
    const EMPTY: Self = Self {
        generation: EMPTY_UNIQUE_GENERATION,
        line_idx: 0,
        data: [0u8; UNIQUE_LINE_BYTES],
    };
}

/// Sparse, byte-addressed, generation-tagged per-instruction `unique` scratch store.
#[derive(Debug)]
pub(crate) struct UniqueScratch {
    lines: Vec<UniqueLine>,
    generation: u64,
    active_lines: usize,
    index_shift: u32,
}

impl Default for UniqueScratch {
    fn default() -> Self {
        Self {
            lines: Vec::new(),
            generation: INITIAL_UNIQUE_GENERATION,
            active_lines: 0,
            index_shift: 0,
        }
    }
}

impl Clone for UniqueScratch {
    fn clone(&self) -> Self {
        if self.active_lines == 0 {
            return Self::default();
        }
        let mut cloned = Self::with_capacity_for(self.active_lines);
        for entry in &self.lines {
            if entry.generation == self.generation {
                cloned.write_line_chunk(entry.line_idx, 0, &entry.data);
            }
        }
        cloned
    }

    fn clone_from(&mut self, source: &Self) {
        self.clear();
        if source.active_lines == 0 {
            return;
        }
        let needed = source.active_lines.saturating_mul(2);
        if self.lines.len() < needed {
            *self = Self::with_capacity_for(source.active_lines);
        }
        for entry in &source.lines {
            if entry.generation == source.generation {
                self.write_line_chunk(entry.line_idx, 0, &entry.data);
            }
        }
    }
}

impl PartialEq for UniqueScratch {
    fn eq(&self, other: &Self) -> bool {
        if self.active_lines == 0 && other.active_lines == 0 {
            return true;
        }
        self.live_nonzero_subset_of(other) && other.live_nonzero_subset_of(self)
    }
}

impl Eq for UniqueScratch {}

impl UniqueScratch {
    fn with_capacity_for(active_lines: usize) -> Self {
        let required = active_lines
            .saturating_mul(2)
            .max(INITIAL_UNIQUE_LINES)
            .checked_next_power_of_two()
            .expect("unique scratch table capacity overflow");
        Self {
            lines: vec![UniqueLine::EMPTY; required],
            generation: INITIAL_UNIQUE_GENERATION,
            active_lines: 0,
            index_shift: u64::BITS - required.trailing_zeros(),
        }
    }

    #[inline]
    const fn slot_index(&self, line_idx: u64) -> usize {
        (line_idx.wrapping_mul(UNIQUE_HASH_MULT) >> self.index_shift) as usize
    }

    #[inline]
    const fn needs_grow(&self) -> bool {
        self.active_lines.saturating_add(1).saturating_mul(2) > self.lines.len()
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let new_len = if self.lines.is_empty() {
            INITIAL_UNIQUE_LINES
        } else {
            self.lines
                .len()
                .checked_mul(2)
                .expect("unique scratch table capacity overflow")
        };
        let new_shift = u64::BITS - new_len.trailing_zeros();
        let mask = new_len - 1;
        let mut next = vec![UniqueLine::EMPTY; new_len];
        let old_gen = self.generation;
        for entry in &self.lines {
            if entry.generation == old_gen {
                let mut slot =
                    (entry.line_idx.wrapping_mul(UNIQUE_HASH_MULT) >> new_shift) as usize;
                while next[slot].generation == INITIAL_UNIQUE_GENERATION {
                    slot = (slot + 1) & mask;
                }
                next[slot] = UniqueLine {
                    generation: INITIAL_UNIQUE_GENERATION,
                    line_idx: entry.line_idx,
                    data: entry.data,
                };
            }
        }
        self.lines = next;
        self.generation = INITIAL_UNIQUE_GENERATION;
        self.index_shift = new_shift;
    }

    #[inline]
    fn find_line(&self, line_idx: u64) -> Option<&UniqueLine> {
        if self.active_lines == 0 {
            return None;
        }
        let mask = self.lines.len() - 1;
        let cur_gen = self.generation;
        let mut slot = self.slot_index(line_idx) & mask;
        loop {
            let entry = &self.lines[slot];
            if entry.generation != cur_gen {
                return None;
            }
            if entry.line_idx == line_idx {
                return Some(entry);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    fn write_line_chunk(&mut self, line_idx: u64, lane: usize, chunk: &[u8]) {
        if self.needs_grow() {
            self.grow();
        }
        let mask = self.lines.len() - 1;
        let cur_gen = self.generation;
        let mut slot = self.slot_index(line_idx) & mask;
        loop {
            let entry = &mut self.lines[slot];
            if entry.generation != cur_gen {
                entry.generation = cur_gen;
                entry.line_idx = line_idx;
                if chunk.len() < UNIQUE_LINE_BYTES {
                    entry.data.fill(0);
                }
                entry.data[lane..lane + chunk.len()].copy_from_slice(chunk);
                self.active_lines += 1;
                return;
            }
            if entry.line_idx == line_idx {
                entry.data[lane..lane + chunk.len()].copy_from_slice(chunk);
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub(crate) fn read_bytes(&self, offset: u64, dst: &mut [u8]) {
        if dst.is_empty() {
            return;
        }
        if self.active_lines == 0 {
            dst.fill(0);
            return;
        }
        let in_line = (offset & UNIQUE_LINE_MASK) as usize;
        if dst.len() <= UNIQUE_LINE_BYTES - in_line {
            match self.find_line(offset >> UNIQUE_LINE_SHIFT) {
                Some(line) => dst.copy_from_slice(&line.data[in_line..in_line + dst.len()]),
                None => dst.fill(0),
            }
            return;
        }
        let mut cursor_off = offset;
        let mut written = 0usize;
        while written < dst.len() {
            let lane = (cursor_off & UNIQUE_LINE_MASK) as usize;
            let chunk = (UNIQUE_LINE_BYTES - lane).min(dst.len() - written);
            match self.find_line(cursor_off >> UNIQUE_LINE_SHIFT) {
                Some(line) => {
                    dst[written..written + chunk].copy_from_slice(&line.data[lane..lane + chunk]);
                }
                None => dst[written..written + chunk].fill(0),
            }
            written += chunk;
            if written < dst.len() {
                let Some(next_off) = cursor_off.checked_add(chunk as u64) else {
                    dst[written..].fill(0);
                    return;
                };
                cursor_off = next_off;
            }
        }
    }

    #[inline]
    pub(crate) fn write_bytes(&mut self, offset: u64, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let in_line = (offset & UNIQUE_LINE_MASK) as usize;
        if src.len() <= UNIQUE_LINE_BYTES - in_line {
            self.write_line_chunk(offset >> UNIQUE_LINE_SHIFT, in_line, src);
            return;
        }
        let mut cursor_off = offset;
        let mut consumed = 0usize;
        while consumed < src.len() {
            let lane = (cursor_off & UNIQUE_LINE_MASK) as usize;
            let chunk = (UNIQUE_LINE_BYTES - lane).min(src.len() - consumed);
            self.write_line_chunk(
                cursor_off >> UNIQUE_LINE_SHIFT,
                lane,
                &src[consumed..consumed + chunk],
            );
            consumed += chunk;
            if consumed < src.len() {
                let Some(next_off) = cursor_off.checked_add(chunk as u64) else {
                    return;
                };
                cursor_off = next_off;
            }
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.active_lines == 0 {
            return;
        }
        self.active_lines = 0;
        if self.lines.len() > MAX_RETAINED_UNIQUE_LINES {
            self.lines = Vec::new();
            self.generation = INITIAL_UNIQUE_GENERATION;
            self.index_shift = 0;
            return;
        }
        if let Some(next_gen) = self.generation.checked_add(1) {
            self.generation = next_gen;
        } else {
            for entry in &mut self.lines {
                entry.generation = EMPTY_UNIQUE_GENERATION;
            }
            self.generation = INITIAL_UNIQUE_GENERATION;
        }
    }

    fn live_nonzero_subset_of(&self, other: &Self) -> bool {
        if self.active_lines == 0 {
            return true;
        }
        let cur_gen = self.generation;
        for entry in &self.lines {
            if entry.generation == cur_gen && entry.data.iter().any(|&b| b != 0) {
                let matches = other
                    .find_line(entry.line_idx)
                    .is_some_and(|rhs| rhs.data == entry.data);
                if !matches {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, size_of};

    use super::*;

    #[test]
    fn unique_line_fits_in_half_cache_line() {
        assert_eq!(size_of::<UniqueLine>(), 32);
        assert_eq!(align_of::<UniqueLine>(), 32);
    }

    #[test]
    fn unique_scratch_growth_wraparound_shrink_and_clone() {
        let mut scratch = UniqueScratch::default();
        let empty_clone = scratch.clone();
        assert_eq!(empty_clone.lines.capacity(), 0);
        assert_eq!(scratch, empty_clone);

        // Force multiple resizes with widely scattered offsets below and above a .sla v4 unique_base.
        let line_count = 200u64;
        for i in 0..line_count {
            let off = if i % 2 == 0 {
                i * 0x1013
            } else {
                0x0041_0d00 + i * 0x1017
            };
            scratch.write_bytes(off, &i.to_le_bytes());
        }
        assert!(scratch.lines.len() >= (line_count as usize) * 2);

        // Non-empty clone pre-sizes in one allocation and preserves every live line.
        let populated_clone = scratch.clone();
        assert_eq!(populated_clone, scratch);
        let expected_cap = (scratch.active_lines * 2)
            .max(INITIAL_UNIQUE_LINES)
            .next_power_of_two();
        assert_eq!(populated_clone.lines.len(), expected_cap);
        for i in 0..line_count {
            let off = if i % 2 == 0 {
                i * 0x1013
            } else {
                0x0041_0d00 + i * 0x1017
            };
            let mut got = [0u8; 8];
            populated_clone.read_bytes(off, &mut got);
            assert_eq!(u64::from_le_bytes(got), i, "offset {off:#x}");
        }

        // Simulate u64::MAX generation wraparound: stale entries must never reappear.
        scratch.generation = u64::MAX;
        for entry in &mut scratch.lines {
            if entry.generation != EMPTY_UNIQUE_GENERATION {
                entry.generation = u64::MAX;
            }
        }
        scratch.clear();
        assert_eq!(scratch.generation, INITIAL_UNIQUE_GENERATION);
        assert_eq!(scratch.active_lines, 0);
        let mut probe = [0xAAu8; 8];
        scratch.read_bytes(0x0041_0d00 + 0x1017, &mut probe);
        assert_eq!(probe, [0u8; 8]);
        assert_eq!(scratch.clone().lines.capacity(), 0);

        // Exceeding MAX_RETAINED_UNIQUE_LINES releases backing memory on clear.
        let oversized = (MAX_RETAINED_UNIQUE_LINES / 2 + 1) as u64;
        for i in 0..oversized {
            scratch.write_bytes(i << UNIQUE_LINE_SHIFT, &[0x5A]);
        }
        assert!(scratch.lines.len() > MAX_RETAINED_UNIQUE_LINES);
        scratch.clear();
        assert_eq!(scratch.lines.len(), 0);
    }

    #[test]
    fn unique_scratch_u64_max_boundary_and_equality() {
        let mut a = UniqueScratch::default();
        let mut b = UniqueScratch::default();
        a.write_bytes(u64::MAX - 2, &[1, 2, 3, 4, 5, 6]);
        let mut buf = [0xFFu8; 6];
        a.read_bytes(u64::MAX - 2, &mut buf);
        assert_eq!(buf, [1, 2, 3, 0, 0, 0]);
        // Must not wrap around to offset 0.
        let mut low = [0xFFu8; 4];
        a.read_bytes(0, &mut low);
        assert_eq!(low, [0u8; 4]);

        // Clearing or overwriting with zeros yields semantic equality regardless of generation.
        a.clear();
        a.write_bytes(0x1234, &[0u8; 8]);
        assert_eq!(a, b);
        a.write_bytes(0x1234, &[7u8]);
        assert_ne!(a, b);
        b.write_bytes(0x1234, &[7u8]);
        assert_eq!(a, b);
    }

    #[test]
    fn unique_scratch_clone_from_reuses_allocation() {
        let mut dst = UniqueScratch::default();
        dst.write_bytes(0x100, &[0xAB; 8]);
        let ptr_before = dst.lines.as_ptr();
        let cap_before = dst.lines.capacity();
        let empty = UniqueScratch::default();
        dst.clone_from(&empty);
        assert_eq!(dst.active_lines, 0);
        assert_eq!(dst.lines.as_ptr(), ptr_before);
        assert_eq!(dst.lines.capacity(), cap_before);
        let mut probe = [0xFFu8; 8];
        dst.read_bytes(0x100, &mut probe);
        assert_eq!(probe, [0u8; 8]);

        let mut src = UniqueScratch::default();
        src.write_bytes(0x200, &[0xCD; 8]);
        dst.clone_from(&src);
        assert_eq!(dst.lines.as_ptr(), ptr_before);
        assert_eq!(dst, src);
        dst.read_bytes(0x200, &mut probe);
        assert_eq!(probe, [0xCD; 8]);
    }
}
