//! Clean-room, safe, `#![no_std]` fixed-capacity least-recently-used (LRU) cache
//! compatible with the `uluru` 3.1.0 public API.

#![no_std]
#![forbid(unsafe_code)]

use core::mem;

/// Sentinel index representing the absence of a linked neighbor or endpoint.
///
/// Because every slot is strictly larger than one byte, no valid array capacity
/// `N` can reach `usize::MAX`, so `NONE` can never collide with a valid slot index.
const NONE: usize = usize::MAX;

#[derive(Debug, Clone)]
struct Node<T> {
    value: T,
    prev: usize,
    next: usize,
}

/// A fixed-capacity, inline-allocated least-recently-used (LRU) cache holding
/// up to `N` entries of type `T`.
///
/// Entries are ordered from most-recently-used (front/head) to
/// least-recently-used (back/tail) using an index-linked doubly-linked list
/// stored directly inside the struct.
#[derive(Debug, Clone)]
pub struct LRUCache<T, const N: usize> {
    slots: [Option<Node<T>>; N],
    len: usize,
    head: usize,
    tail: usize,
}

impl<T, const N: usize> Default for LRUCache<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> LRUCache<T, N> {
    /// Creates an empty cache with capacity `N`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            slots: [const { None }; N],
            len: 0,
            head: NONE,
            tail: NONE,
        }
    }

    /// Inserts `val` as the most-recently-used entry.
    ///
    /// If the cache is already at capacity `N`, evicts and returns the
    /// least-recently-used entry. When `N == 0`, returns `Some(val)` directly.
    pub fn insert(&mut self, val: T) -> Option<T> {
        if N == 0 {
            return Some(val);
        }

        if self.len < N {
            let idx = self.len;
            self.len += 1;
            let old_head = self.head;
            if let Some(slot) = self.slots.get_mut(idx) {
                *slot = Some(Node {
                    value: val,
                    prev: NONE,
                    next: old_head,
                });
            }
            if old_head != NONE {
                if let Some(head_node) = self.slots.get_mut(old_head).and_then(Option::as_mut) {
                    head_node.prev = idx;
                }
            } else {
                self.tail = idx;
            }
            self.head = idx;
            None
        } else {
            let victim = self.tail;
            let evicted = self
                .slots
                .get_mut(victim)
                .and_then(Option::as_mut)
                .map(|node| mem::replace(&mut node.value, val));
            self.promote(victim);
            evicted
        }
    }

    /// Scans entries from most-recently-used to least-recently-used and returns
    /// a mutable reference to the first entry matching `pred`, promoting it to
    /// the front of the cache.
    pub fn find<F>(&mut self, mut pred: F) -> Option<&mut T>
    where
        F: FnMut(&T) -> bool,
    {
        let mut cursor = self.head;
        while cursor != NONE {
            let Some(node) = self.slots.get(cursor).and_then(Option::as_ref) else {
                break;
            };
            if pred(&node.value) {
                self.promote(cursor);
                return self
                    .slots
                    .get_mut(cursor)
                    .and_then(Option::as_mut)
                    .map(|matched| &mut matched.value);
            }
            cursor = node.next;
        }
        None
    }

    /// Scans entries from most-recently-used to least-recently-used, applying
    /// `pred` to each entry until it returns `Some(result)`.
    ///
    /// When `pred` returns `Some(result)`, the matching entry is promoted to
    /// the front of the cache and `Some(result)` is returned. When `pred`
    /// returns `None`, the cache order is unchanged (any in-place mutations
    /// made by `pred` remain visible).
    pub fn lookup<F, R>(&mut self, mut pred: F) -> Option<R>
    where
        F: FnMut(&mut T) -> Option<R>,
    {
        let mut cursor = self.head;
        while cursor != NONE {
            let Some(node) = self.slots.get_mut(cursor).and_then(Option::as_mut) else {
                break;
            };
            let next = node.next;
            if let Some(found) = pred(&mut node.value) {
                self.promote(cursor);
                return Some(found);
            }
            cursor = next;
        }
        None
    }

    /// Returns the number of entries currently stored in the cache.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the cache contains no entries.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes and drops all entries from the cache.
    #[inline]
    pub fn clear(&mut self) {
        let count = self.len;
        self.len = 0;
        self.head = NONE;
        self.tail = NONE;
        for slot in self.slots.iter_mut().take(count).rev() {
            *slot = None;
        }
    }

    /// Returns a shared reference to the most-recently-used entry, if any.
    #[inline]
    #[must_use]
    pub fn front(&self) -> Option<&T> {
        self.slots
            .get(self.head)
            .and_then(Option::as_ref)
            .map(|node| &node.value)
    }

    /// Returns a mutable reference to the most-recently-used entry, if any.
    #[inline]
    #[must_use]
    pub fn front_mut(&mut self) -> Option<&mut T> {
        self.slots
            .get_mut(self.head)
            .and_then(Option::as_mut)
            .map(|node| &mut node.value)
    }

    /// Returns a shared reference to the `index`-th most-recently-used entry
    /// (where `0` is the front), or `None` if `index >= self.len()`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&T> {
        self.iter().nth(index)
    }

    /// Scans entries from most-recently-used to least-recently-used, promotes
    /// the first entry matching `pred` to the front, and returns `true` if a
    /// match was found.
    pub fn touch<F>(&mut self, pred: F) -> bool
    where
        F: FnMut(&T) -> bool,
    {
        self.find(pred).is_some()
    }

    /// Returns an iterator over references to all entries from
    /// most-recently-used to least-recently-used without altering their order.
    #[inline]
    pub fn iter(&self) -> Iter<'_, T, N> {
        Iter {
            slots: &self.slots,
            cursor: self.head,
        }
    }

    /// Moves an existing occupied slot `idx` to the front (head) of the list.
    fn promote(&mut self, idx: usize) {
        if self.head == idx {
            return;
        }
        let Some((prev, next)) = self
            .slots
            .get(idx)
            .and_then(Option::as_ref)
            .map(|node| (node.prev, node.next))
        else {
            return;
        };

        if let Some(prev_node) = self.slots.get_mut(prev).and_then(Option::as_mut) {
            prev_node.next = next;
        }
        if next != NONE {
            if let Some(next_node) = self.slots.get_mut(next).and_then(Option::as_mut) {
                next_node.prev = prev;
            }
        } else {
            self.tail = prev;
        }

        let old_head = self.head;
        if let Some(curr) = self.slots.get_mut(idx).and_then(Option::as_mut) {
            curr.prev = NONE;
            curr.next = old_head;
        }
        if let Some(head_node) = self.slots.get_mut(old_head).and_then(Option::as_mut) {
            head_node.prev = idx;
        }
        self.head = idx;
    }
}

/// Iterator over entries in an [`LRUCache`] from most-recently-used to
/// least-recently-used.
#[derive(Debug)]
pub struct Iter<'a, T, const N: usize> {
    slots: &'a [Option<Node<T>>; N],
    cursor: usize,
}

impl<'a, T, const N: usize> Iterator for Iter<'a, T, N> {
    type Item = &'a T;

    fn next(&mut self) -> Option<&'a T> {
        let node = self.slots.get(self.cursor).and_then(Option::as_ref)?;
        self.cursor = node.next;
        Some(&node.value)
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use alloc::{vec, vec::Vec};
    use core::cell::Cell;

    use super::{Iter, LRUCache};

    struct Opaque(u32);

    struct Tracked<'a> {
        id: u32,
        drops: &'a Cell<usize>,
    }

    impl Drop for Tracked<'_> {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn empty_const_and_default() {
        const EMPTY: LRUCache<Opaque, 4> = LRUCache::new();
        let mut cache = EMPTY;
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert!(cache.front().is_none());
        assert!(cache.front_mut().is_none());
        assert!(cache.get(0).is_none());
        assert_eq!(cache.iter().count(), 0);
        assert!(cache.find(|_| true).is_none());
        assert!(cache.lookup(|_| Some(1u8)).is_none());
        assert!(!cache.touch(|_| true));
        cache.clear();
        assert!(cache.is_empty());

        let mut def: LRUCache<Opaque, 2> = LRUCache::default();
        assert!(def.is_empty());
        assert_eq!(def.len(), 0);
        assert!(def.insert(Opaque(7)).is_none());
        assert_eq!(def.front().map(|o| o.0), Some(7));
        assert!(def.find(|o| o.0 == 7).is_some());
    }

    #[test]
    fn zero_capacity() {
        let mut cache: LRUCache<u32, 0> = LRUCache::new();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.insert(42), Some(42));
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.front(), None);
        assert_eq!(cache.front_mut(), None);
        assert_eq!(cache.get(0), None);
        assert_eq!(cache.find(|_| true), None);
        assert_eq!(cache.lookup(|_| Some(7)), None);
        assert!(!cache.touch(|_| true));
        assert_eq!(cache.iter().next(), None);
        cache.clear();
    }

    #[test]
    fn single_capacity() {
        let mut cache: LRUCache<u32, 1> = LRUCache::new();
        assert_eq!(cache.insert(1), None);
        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());
        assert_eq!(cache.front(), Some(&1));
        assert_eq!(cache.get(0), Some(&1));
        assert_eq!(cache.get(1), None);
        assert!(cache.touch(|&v| v == 1));
        assert!(!cache.touch(|&v| v == 2));
        assert_eq!(cache.find(|&v| v == 1).copied(), Some(1));
        assert_eq!(
            cache.lookup(|v| {
                *v += 10;
                Some(*v)
            }),
            Some(11)
        );
        assert_eq!(cache.insert(2), Some(11));
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![2]);
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.insert(3), None);
        assert_eq!(cache.front(), Some(&3));
    }

    #[test]
    fn insert_evict_and_mru_order() {
        let mut cache: LRUCache<u32, 3> = LRUCache::new();
        assert_eq!(cache.insert(10), None);
        assert_eq!(cache.insert(20), None);
        assert_eq!(cache.insert(30), None);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![30, 20, 10]);
        assert_eq!(
            (0..4).map(|i| cache.get(i).copied()).collect::<Vec<_>>(),
            vec![Some(30), Some(20), Some(10), None]
        );

        // Promote tail -> head.
        assert!(cache.touch(|&v| v == 10));
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![10, 30, 20]);
        assert_eq!(cache.get(0), Some(&10));
        assert_eq!(cache.get(1), Some(&30));
        assert_eq!(cache.get(2), Some(&20));

        // Promote head -> head (no-op).
        assert!(cache.touch(|&v| v == 10));
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![10, 30, 20]);

        // Evicts least-recently-used (20).
        assert_eq!(cache.insert(40), Some(20));
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![40, 10, 30]);
        assert_eq!(
            (0..4).map(|i| cache.get(i).copied()).collect::<Vec<_>>(),
            vec![Some(40), Some(10), Some(30), None]
        );

        // Promote middle -> head via find and mutate in place.
        let mut visited = Vec::new();
        let entry = cache.find(|&v| {
            visited.push(v);
            v == 10
        });
        assert_eq!(visited, vec![40, 10]);
        let Some(val) = entry else {
            panic!("expected to find 10");
        };
        *val = 15;
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![15, 40, 30]);
    }

    #[test]
    fn lookup_mutation_and_order() {
        let mut cache: LRUCache<(u32, u32), 3> = LRUCache::new();
        assert_eq!(cache.insert((1, 100)), None);
        assert_eq!(cache.insert((2, 200)), None);
        assert_eq!(cache.insert((3, 300)), None);

        // Returning None preserves mutation without reordering.
        let mut seen = Vec::new();
        let miss: Option<u32> = cache.lookup(|pair| {
            seen.push(pair.0);
            if pair.0 == 1 {
                pair.1 += 5;
            }
            None
        });
        assert_eq!(miss, None);
        assert_eq!(seen, vec![3, 2, 1]);
        assert_eq!(
            cache.iter().copied().collect::<Vec<_>>(),
            vec![(3, 300), (2, 200), (1, 105)]
        );

        // Returning Some stops early and promotes matched item.
        seen.clear();
        let hit = cache.lookup(|pair| {
            seen.push(pair.0);
            if pair.0 == 2 {
                pair.1 += 7;
                Some(pair.1)
            } else {
                None
            }
        });
        assert_eq!(hit, Some(207));
        assert_eq!(seen, vec![3, 2]);
        assert_eq!(
            cache.iter().copied().collect::<Vec<_>>(),
            vec![(2, 207), (3, 300), (1, 105)]
        );
    }

    #[test]
    fn front_mut_and_duplicate_matches_mru() {
        let mut cache: LRUCache<(u32, u32), 3> = LRUCache::new();
        assert_eq!(cache.insert((1, 10)), None);
        assert_eq!(cache.insert((1, 20)), None);
        assert_eq!(cache.insert((2, 30)), None);

        if let Some(front) = cache.front_mut() {
            front.1 = 31;
        }
        assert_eq!(cache.front(), Some(&(2, 31)));

        let matched = cache.find(|&(k, _)| k == 1).copied();
        assert_eq!(matched, Some((1, 20)));
        assert_eq!(
            cache.iter().copied().collect::<Vec<_>>(),
            vec![(1, 20), (2, 31), (1, 10)]
        );
    }

    #[test]
    fn iterator_is_fused_and_does_not_reorder() {
        let mut cache: LRUCache<u32, 2> = LRUCache::new();
        assert_eq!(cache.insert(5), None);
        assert_eq!(cache.insert(6), None);

        let mut it = cache.iter();
        assert_eq!(it.next(), Some(&6));
        assert_eq!(it.next(), Some(&5));
        assert_eq!(it.next(), None);
        assert_eq!(it.next(), None);

        assert_eq!(cache.front(), Some(&6));
    }

    #[test]
    fn drop_counts_and_clear_reuse() {
        let drops = Cell::new(0usize);
        {
            let mut cache: LRUCache<Tracked<'_>, 2> = LRUCache::new();
            assert!(
                cache
                    .insert(Tracked {
                        id: 1,
                        drops: &drops
                    })
                    .is_none()
            );
            assert!(
                cache
                    .insert(Tracked {
                        id: 2,
                        drops: &drops
                    })
                    .is_none()
            );
            assert_eq!(drops.get(), 0);

            let evicted = cache.insert(Tracked {
                id: 3,
                drops: &drops,
            });
            let Some(evicted) = evicted else {
                panic!("expected eviction");
            };
            assert_eq!(evicted.id, 1);
            assert_eq!(drops.get(), 0);
            drop(evicted);
            assert_eq!(drops.get(), 1);

            cache.clear();
            assert_eq!(drops.get(), 3);
            assert!(cache.is_empty());

            assert!(
                cache
                    .insert(Tracked {
                        id: 4,
                        drops: &drops
                    })
                    .is_none()
            );
            assert_eq!(cache.len(), 1);
            assert_eq!(cache.front().map(|t| t.id), Some(4));
        }
        assert_eq!(drops.get(), 4);
    }

    #[test]
    fn clone_and_debug_and_zst() {
        let mut cache: LRUCache<u32, 3> = LRUCache::new();
        assert_eq!(cache.insert(1), None);
        assert_eq!(cache.insert(2), None);
        let mut cloned = cache.clone();
        assert_eq!(cloned.insert(3), None);
        assert_eq!(cache.iter().copied().collect::<Vec<_>>(), vec![2, 1]);
        assert_eq!(cloned.iter().copied().collect::<Vec<_>>(), vec![3, 2, 1]);
        let debug_text = alloc::format!("{cloned:?}");
        assert!(!debug_text.is_empty());

        let mut zst: LRUCache<(), 2> = LRUCache::new();
        assert_eq!(zst.insert(()), None);
        assert_eq!(zst.insert(()), None);
        assert_eq!(zst.insert(()), Some(()));
        assert_eq!(zst.len(), 2);
    }

    #[test]
    fn api_signatures_and_auto_traits() {
        fn assert_send_sync_unpin<T: Send + Sync + Unpin>() {}
        assert_send_sync_unpin::<LRUCache<u32, 8>>();
        assert_send_sync_unpin::<Iter<'static, u32, 8>>();

        type PredFn = fn(&u32) -> bool;
        type LookupPredFn = fn(&mut u32) -> Option<u64>;
        type FindFn = fn(&mut LRUCache<u32, 4>, PredFn) -> Option<&mut u32>;
        type LookupFn = fn(&mut LRUCache<u32, 4>, LookupPredFn) -> Option<u64>;
        type TouchFn = fn(&mut LRUCache<u32, 4>, PredFn) -> bool;

        let new_fn: fn() -> LRUCache<u32, 4> = LRUCache::new;
        let ins_fn: fn(&mut LRUCache<u32, 4>, u32) -> Option<u32> = LRUCache::insert;
        let find_fn: FindFn = LRUCache::find;
        let lookup_fn: LookupFn = LRUCache::lookup;
        let len_fn: fn(&LRUCache<u32, 4>) -> usize = LRUCache::len;
        let empty_fn: fn(&LRUCache<u32, 4>) -> bool = LRUCache::is_empty;
        let clear_fn: fn(&mut LRUCache<u32, 4>) = LRUCache::clear;
        let front_fn: fn(&LRUCache<u32, 4>) -> Option<&u32> = LRUCache::front;
        let front_mut_fn: fn(&mut LRUCache<u32, 4>) -> Option<&mut u32> = LRUCache::front_mut;
        let get_fn: fn(&LRUCache<u32, 4>, usize) -> Option<&u32> = LRUCache::get;
        let touch_fn: TouchFn = LRUCache::touch;
        let iter_fn: fn(&LRUCache<u32, 4>) -> Iter<'_, u32, 4> = LRUCache::iter;

        let mut c = new_fn();
        assert_eq!(ins_fn(&mut c, 9), None);
        assert_eq!(len_fn(&c), 1);
        assert!(!empty_fn(&c));
        assert_eq!(front_fn(&c), Some(&9));
        assert_eq!(front_mut_fn(&mut c), Some(&mut 9));
        assert_eq!(get_fn(&c, 0), Some(&9));
        assert_eq!(find_fn(&mut c, |&v| v == 9), Some(&mut 9));
        assert_eq!(lookup_fn(&mut c, |v| Some(u64::from(*v))), Some(9));
        assert!(touch_fn(&mut c, |&v| v == 9));
        assert_eq!(iter_fn(&c).next(), Some(&9));
        clear_fn(&mut c);
        assert!(empty_fn(&c));
    }

    fn run_differential<const N: usize>(seed: u64, steps: usize) {
        let mut state = seed;
        let mut next_u32 = || -> u32 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 32) as u32
        };

        let mut cache: LRUCache<u32, N> = LRUCache::new();
        let mut model: Vec<u32> = Vec::new();
        let key_space = (N.max(1) * 2) as u32;

        for _ in 0..steps {
            match next_u32() % 6 {
                0 | 1 => {
                    let v = next_u32() % key_space;
                    let got = cache.insert(v);
                    let expected = if N == 0 {
                        Some(v)
                    } else {
                        let ev = if model.len() == N { model.pop() } else { None };
                        model.insert(0, v);
                        ev
                    };
                    assert_eq!(got, expected);
                }
                2 => {
                    let target = next_u32() % key_space;
                    let bump = next_u32() % 5;
                    let got = cache.find(|&v| v == target).map(|slot| {
                        *slot = (*slot + bump) % key_space;
                        *slot
                    });
                    let expected = model.iter().position(|&v| v == target).map(|pos| {
                        let mut v = model.remove(pos);
                        v = (v + bump) % key_space;
                        model.insert(0, v);
                        v
                    });
                    assert_eq!(got, expected);
                }
                3 => {
                    let target = next_u32() % key_space;
                    let hit_mode = next_u32() % 2 == 0;
                    let got = cache.lookup(|slot| {
                        if *slot == target {
                            *slot = (*slot + 1) % key_space;
                            if hit_mode { Some(*slot) } else { None }
                        } else {
                            None
                        }
                    });
                    let mut expected = None;
                    let mut promote_pos = None;
                    for (pos, slot) in model.iter_mut().enumerate() {
                        if *slot == target {
                            *slot = (*slot + 1) % key_space;
                            if hit_mode {
                                expected = Some(*slot);
                                promote_pos = Some(pos);
                                break;
                            }
                        }
                    }
                    if let Some(pos) = promote_pos {
                        let v = model.remove(pos);
                        model.insert(0, v);
                    }
                    assert_eq!(got, expected);
                }
                4 => {
                    let target = next_u32() % key_space;
                    let got = cache.touch(|&v| v == target);
                    let expected = if let Some(pos) = model.iter().position(|&v| v == target) {
                        let v = model.remove(pos);
                        model.insert(0, v);
                        true
                    } else {
                        false
                    };
                    assert_eq!(got, expected);
                }
                _ => {
                    if next_u32() % 10 == 0 {
                        cache.clear();
                        model.clear();
                    } else if let (Some(cf), Some(mf)) = (cache.front_mut(), model.first_mut()) {
                        let nv = next_u32() % key_space;
                        *cf = nv;
                        *mf = nv;
                    }
                }
            }

            assert_eq!(cache.len(), model.len());
            assert_eq!(cache.is_empty(), model.is_empty());
            assert_eq!(cache.front(), model.first());
            let actual: Vec<u32> = cache.iter().copied().collect();
            assert_eq!(actual, model);
            for i in 0..=N {
                assert_eq!(cache.get(i), model.get(i));
            }
        }
    }

    #[test]
    fn differential_against_vec_model() {
        run_differential::<0>(0x1, 200);
        run_differential::<1>(0x2, 400);
        run_differential::<2>(0x3, 600);
        run_differential::<3>(0x4, 800);
        run_differential::<5>(0x5, 1_000);
        run_differential::<16>(0x6, 1_000);
    }

    #[test]
    fn capacity_64_matches_gix_pack_usage() {
        let mut cache: LRUCache<u32, 64> = LRUCache::new();
        for i in 0..128 {
            let evicted = cache.insert(i);
            if i < 64 {
                assert_eq!(evicted, None);
            } else {
                assert_eq!(evicted, Some(i - 64));
            }
        }
        assert_eq!(cache.len(), 64);
        assert_eq!(cache.front(), Some(&127));
        assert_eq!(cache.get(63), Some(&64));
        assert_eq!(cache.get(64), None);
    }
}
