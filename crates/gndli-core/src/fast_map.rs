//! Deterministic, `no_std`-compatible fast hash collections and compact bitset primitives.
//!
//! [`FastMap`] and [`FastSet`] combine `hashbrown` SwissTables with `rustc-hash`'s
//! deterministic `FxBuildHasher` (zero OS RNG, zero `RandomState`). Keep `BTreeMap`
//! and `BTreeSet` for public outputs, merge boundaries, and untrusted inputs that could
//! trigger hash-collision DoS (such as untrusted `.sla` v4 section IDs).

use alloc::vec::Vec;

/// Deterministic non-cryptographic hasher shared across internal hot-path maps.
pub type FastHasher = rustc_hash::FxHasher;

/// Deterministic build hasher constructing [`FastHasher`] with zero OS entropy.
pub type FastBuildHasher = rustc_hash::FxBuildHasher;

/// High-throughput deterministic hash map backed by `hashbrown` + `rustc-hash`.
pub type FastMap<K, V> = hashbrown::HashMap<K, V, FastBuildHasher>;

/// High-throughput deterministic hash set backed by `hashbrown` + `rustc-hash`.
pub type FastSet<K> = hashbrown::HashSet<K, FastBuildHasher>;

/// Entry view returned by [`FastMap::entry`].
pub type FastEntry<'a, K, V> = hashbrown::hash_map::Entry<'a, K, V, FastBuildHasher>;

/// Create an empty [`FastMap`].
#[must_use]
pub fn new_fast_map<K, V>() -> FastMap<K, V> {
    FastMap::with_hasher(FastBuildHasher::default())
}

/// Create an empty [`FastMap`] pre-allocated for at least `capacity` entries.
#[must_use]
pub fn new_fast_map_with_capacity<K, V>(capacity: usize) -> FastMap<K, V> {
    FastMap::with_capacity_and_hasher(capacity, FastBuildHasher::default())
}

/// Create an empty [`FastSet`].
#[must_use]
pub fn new_fast_set<K>() -> FastSet<K> {
    FastSet::with_hasher(FastBuildHasher::default())
}

/// Create an empty [`FastSet`] pre-allocated for at least `capacity` elements.
#[must_use]
pub fn new_fast_set_with_capacity<K>(capacity: usize) -> FastSet<K> {
    FastSet::with_capacity_and_hasher(capacity, FastBuildHasher::default())
}

/// Canonical deterministic `serde` adapters for [`FastMap`] and [`FastSet`].
///
/// Maps are encoded as a sorted `Vec<(K, V)>` (and sets via [`serde_fast::set`] as a sorted `Vec<K>`)
/// so JSON and `postcard` output is byte-for-byte deterministic regardless of hash-table
/// probe order and supports non-string keys in JSON.
pub mod serde_fast {
    use alloc::vec::Vec;
    use core::hash::Hash;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::{FastMap, new_fast_map_with_capacity};

    /// Serialize a [`FastMap`] as a key-sorted sequence of `(K, V)` pairs.
    pub fn serialize<K, V, S>(map: &FastMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        K: Ord + Serialize,
        V: Serialize,
        S: Serializer,
    {
        let mut entries: Vec<(&K, &V)> = map.iter().collect();
        entries.sort_unstable_by_key(|(lhs, _)| *lhs);
        entries.serialize(serializer)
    }

    /// Deserialize a [`FastMap`] from a sequence of `(K, V)` pairs.
    pub fn deserialize<'de, K, V, D>(deserializer: D) -> Result<FastMap<K, V>, D::Error>
    where
        K: Eq + Hash + Deserialize<'de>,
        V: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        let entries = Vec::<(K, V)>::deserialize(deserializer)?;
        let mut map = new_fast_map_with_capacity(entries.len());
        for (key, value) in entries {
            map.insert(key, value);
        }
        Ok(map)
    }

    /// Canonical sorted-sequence `serde` adapter for [`super::FastSet`].
    pub mod set {
        use alloc::vec::Vec;
        use core::hash::Hash;

        use serde::{Deserialize, Deserializer, Serialize, Serializer};

        use super::super::{FastSet, new_fast_set_with_capacity};

        /// Serialize a [`FastSet`] as a sorted sequence of `K` elements.
        pub fn serialize<K, S>(values: &FastSet<K>, serializer: S) -> Result<S::Ok, S::Error>
        where
            K: Ord + Serialize,
            S: Serializer,
        {
            let mut items: Vec<&K> = values.iter().collect();
            items.sort_unstable();
            items.serialize(serializer)
        }

        /// Deserialize a [`FastSet`] from a sequence of `K` elements.
        pub fn deserialize<'de, K, D>(deserializer: D) -> Result<FastSet<K>, D::Error>
        where
            K: Eq + Hash + Deserialize<'de>,
            D: Deserializer<'de>,
        {
            let items = Vec::<K>::deserialize(deserializer)?;
            let mut out = new_fast_set_with_capacity(items.len());
            for item in items {
                out.insert(item);
            }
            Ok(out)
        }
    }
}

/// Compact growable bitset with an inline `u64` fast path for bits `0..64`.
///
/// Trailing zero words in the spill vector are always trimmed so `PartialEq`, `Eq`,
/// and `Hash` are canonical.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct LocalBitSet {
    inline: u64,
    spill: Vec<u64>,
}

impl LocalBitSet {
    /// Create an empty [`LocalBitSet`] without heap allocation.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inline: 0,
            spill: Vec::new(),
        }
    }

    /// Insert `bit`, returning `true` if it was not previously present.
    pub fn insert(&mut self, bit: usize) -> bool {
        let word_idx = bit / 64;
        let mask = 1u64 << (bit % 64);
        if word_idx == 0 {
            let was_set = (self.inline & mask) != 0;
            self.inline |= mask;
            return !was_set;
        }
        let spill_idx = word_idx - 1;
        if spill_idx >= self.spill.len() {
            self.spill.resize(spill_idx + 1, 0);
        }
        let word = &mut self.spill[spill_idx];
        let was_set = (*word & mask) != 0;
        *word |= mask;
        !was_set
    }

    /// Remove `bit`, returning `true` if it was previously present.
    pub fn remove(&mut self, bit: usize) -> bool {
        let word_idx = bit / 64;
        let mask = 1u64 << (bit % 64);
        if word_idx == 0 {
            let was_set = (self.inline & mask) != 0;
            self.inline &= !mask;
            return was_set;
        }
        let spill_idx = word_idx - 1;
        let Some(word) = self.spill.get_mut(spill_idx) else {
            return false;
        };
        let was_set = (*word & mask) != 0;
        if was_set {
            *word &= !mask;
            self.trim_spill();
        }
        was_set
    }

    /// Return `true` if `bit` is currently present in the set.
    #[must_use]
    pub fn contains(&self, bit: usize) -> bool {
        let word_idx = bit / 64;
        let mask = 1u64 << (bit % 64);
        if word_idx == 0 {
            return (self.inline & mask) != 0;
        }
        let spill_idx = word_idx - 1;
        self.spill
            .get(spill_idx)
            .is_some_and(|word| (*word & mask) != 0)
    }

    /// Insert all bits from `other` into `self`, returning `true` if `self` changed.
    pub fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let new_inline = self.inline | other.inline;
        if new_inline != self.inline {
            self.inline = new_inline;
            changed = true;
        }
        if other.spill.len() > self.spill.len() {
            self.spill.resize(other.spill.len(), 0);
        }
        for (dst, &src) in self.spill.iter_mut().zip(other.spill.iter()) {
            let merged = *dst | src;
            if merged != *dst {
                *dst = merged;
                changed = true;
            }
        }
        if changed {
            self.trim_spill();
        }
        changed
    }

    /// Retain only bits also present in `other`, returning `true` if `self` changed.
    pub fn intersect_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let new_inline = self.inline & other.inline;
        if new_inline != self.inline {
            self.inline = new_inline;
            changed = true;
        }
        if self.spill.len() > other.spill.len() {
            self.spill.truncate(other.spill.len());
            changed = true;
        }
        for (dst, &src) in self.spill.iter_mut().zip(other.spill.iter()) {
            let masked = *dst & src;
            if masked != *dst {
                *dst = masked;
                changed = true;
            }
        }
        if changed {
            self.trim_spill();
        }
        changed
    }

    /// Remove all bits present in `other` from `self`, returning `true` if `self` changed.
    pub fn difference_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        let new_inline = self.inline & !other.inline;
        if new_inline != self.inline {
            self.inline = new_inline;
            changed = true;
        }
        for (dst, &src) in self.spill.iter_mut().zip(other.spill.iter()) {
            let diff = *dst & !src;
            if diff != *dst {
                *dst = diff;
                changed = true;
            }
        }
        if changed {
            self.trim_spill();
        }
        changed
    }

    /// Remove all bits from the set while keeping allocated spill capacity.
    pub fn clear(&mut self) {
        self.inline = 0;
        self.spill.clear();
    }

    /// Return `true` if the set contains no bits.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inline == 0 && self.spill.is_empty()
    }

    /// Return the total number of set bits.
    #[must_use]
    pub fn len(&self) -> usize {
        let mut total = self.inline.count_ones() as usize;
        for &word in &self.spill {
            total += word.count_ones() as usize;
        }
        total
    }

    /// Iterate over all set bit indices in strictly ascending order.
    #[must_use]
    pub fn iter(&self) -> LocalBitSetIter<'_> {
        LocalBitSetIter {
            current_word: self.inline,
            word_idx: 0,
            spill: &self.spill,
        }
    }

    fn trim_spill(&mut self) {
        while matches!(self.spill.last(), Some(&0)) {
            self.spill.pop();
        }
    }
}

impl FromIterator<usize> for LocalBitSet {
    fn from_iter<T: IntoIterator<Item = usize>>(iter: T) -> Self {
        let mut set = Self::new();
        for bit in iter {
            set.insert(bit);
        }
        set
    }
}

impl Extend<usize> for LocalBitSet {
    fn extend<T: IntoIterator<Item = usize>>(&mut self, iter: T) {
        for bit in iter {
            self.insert(bit);
        }
    }
}

impl<'a> IntoIterator for &'a LocalBitSet {
    type Item = usize;
    type IntoIter = LocalBitSetIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Ascending iterator over set bit indices inside a [`LocalBitSet`].
#[derive(Clone, Debug)]
pub struct LocalBitSetIter<'a> {
    current_word: u64,
    word_idx: usize,
    spill: &'a [u64],
}

impl Iterator for LocalBitSetIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        while self.current_word == 0 {
            let spill_idx = self.word_idx;
            let &next_word = self.spill.get(spill_idx)?;
            self.word_idx += 1;
            self.current_word = next_word;
        }
        let tz = self.current_word.trailing_zeros() as usize;
        self.current_word &= self.current_word - 1;
        Some(self.word_idx * 64 + tz)
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    use serde::{Deserialize, Serialize};

    use super::{
        FastMap, FastSet, LocalBitSet, new_fast_map, new_fast_map_with_capacity, new_fast_set,
        new_fast_set_with_capacity, serde_fast,
    };

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct Wrapper {
        #[serde(with = "serde_fast")]
        map: FastMap<(u32, u32), u64>,
        #[serde(with = "serde_fast::set")]
        set: FastSet<u32>,
    }

    #[test]
    fn fast_map_and_set_basic_and_borrow_lookup() {
        let mut map = new_fast_map_with_capacity(4);
        map.insert(String::from("alpha"), 1u32);
        map.insert(String::from("beta"), 2u32);
        assert_eq!(map.get("alpha"), Some(&1));
        assert_eq!(map.get("gamma"), None);

        let mut set = new_fast_set_with_capacity(4);
        assert!(set.insert(10u64));
        assert!(!set.insert(10u64));
        assert!(set.contains(&10u64));
    }

    #[test]
    fn serde_fast_is_deterministic_across_insertion_orders() {
        let mut w1 = Wrapper {
            map: new_fast_map(),
            set: new_fast_set(),
        };
        let mut w2 = Wrapper {
            map: new_fast_map(),
            set: new_fast_set(),
        };
        for (k, v) in [((3, 1), 30), ((1, 2), 10), ((1, 1), 11), ((2, 0), 20)] {
            w1.map.insert(k, v);
        }
        for (k, v) in [((2, 0), 20), ((1, 1), 11), ((3, 1), 30), ((1, 2), 10)] {
            w2.map.insert(k, v);
        }
        for x in [9, 2, 7, 1] {
            w1.set.insert(x);
        }
        for x in [1, 7, 2, 9] {
            w2.set.insert(x);
        }

        let b1 = postcard::to_allocvec(&w1).expect("encode w1");
        let b2 = postcard::to_allocvec(&w2).expect("encode w2");
        assert_eq!(b1, b2);
        let decoded: Wrapper = postcard::from_bytes(&b1).expect("decode");
        assert_eq!(decoded, w1);

        #[cfg(feature = "std")]
        {
            let j1 = serde_json::to_string(&w1).expect("json w1");
            let j2 = serde_json::to_string(&w2).expect("json w2");
            assert_eq!(j1, j2);
            let jdec: Wrapper = serde_json::from_str(&j1).expect("json decode");
            assert_eq!(jdec, w1);
        }
    }

    #[test]
    fn local_bitset_inline_and_spill_ops() {
        let mut a = LocalBitSet::new();
        assert!(a.is_empty());
        assert_eq!(a.len(), 0);
        assert!(a.insert(0));
        assert!(!a.insert(0));
        assert!(a.insert(63));
        assert!(a.spill.is_empty());
        assert!(a.insert(64));
        assert!(a.insert(200));
        assert_eq!(a.len(), 4);
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 63, 64, 200]);

        let mut b: LocalBitSet = [63, 128, 200].into_iter().collect();
        let mut inter = a.clone();
        assert!(inter.intersect_with(&b));
        assert_eq!(inter.iter().collect::<Vec<_>>(), vec![63, 200]);
        assert!(!inter.intersect_with(&b));

        let mut uni = a.clone();
        assert!(uni.union_with(&b));
        assert_eq!(uni.iter().collect::<Vec<_>>(), vec![0, 63, 64, 128, 200]);
        assert!(!uni.union_with(&b));

        assert!(a.difference_with(&b));
        assert_eq!(a.iter().collect::<Vec<_>>(), vec![0, 64]);
        assert!(a.remove(64));
        assert!(!a.remove(64));
        assert!(a.spill.is_empty());

        b.clear();
        assert!(b.is_empty());
        assert_eq!(b, LocalBitSet::new());
    }
}
