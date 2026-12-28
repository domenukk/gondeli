// SPDX-License-Identifier: MIT OR Apache-2.0
/* Category: cpp_templates */
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif

template <typename T, std::size_t Cap>
class StaticVec {
    std::array<T, Cap> buf_{};
    std::size_t len_{0};
public:
    bool push(const T &val) {
        if (len_ >= Cap) {
            return false;
        }
        buf_[len_++] = val;
        return true;
    }
    std::size_t size() const { return len_; }
    T &operator[](std::size_t i) { return buf_[i]; }
    const T &operator[](std::size_t i) const { return buf_[i]; }
    T *data() { return buf_.data(); }
    const T *data() const { return buf_.data(); }
};

template <typename T, typename Cmp>
NOINLINE void insertion_sort(T *items, std::size_t n, Cmp cmp) {
    for (std::size_t i = 1; i < n; i++) {
        T key = items[i];
        std::size_t j = i;
        while (j > 0 && cmp(key, items[j - 1])) {
            items[j] = items[j - 1];
            j--;
        }
        items[j] = key;
    }
}

template <typename T>
NOINLINE int binary_search_idx(const T *items, std::size_t n, const T &target) {
    std::size_t lo = 0;
    std::size_t hi = n;
    while (lo < hi) {
        std::size_t mid = lo + (hi - lo) / 2;
        if (items[mid] < target) {
            lo = mid + 1;
        } else if (target < items[mid]) {
            hi = mid;
        } else {
            return static_cast<int>(mid);
        }
    }
    return -1;
}

template <typename T, typename Acc, typename Fn>
NOINLINE Acc fold_left(const T *items, std::size_t n, Acc init, Fn fn) {
    for (std::size_t i = 0; i < n; i++) {
        init = fn(init, items[i]);
    }
    return init;
}

struct Record {
    uint32_t key{0};
    int32_t val{0};
};

int main() {
    StaticVec<int32_t, 32> nums;
    uint32_t rng = 0x517cc1b7u;
    for (int i = 0; i < 24; i++) {
        rng = rng * 1664525u + 1013904223u;
        nums.push(static_cast<int32_t>((rng >> 20) % 200u) - 50);
    }
    int32_t probe = nums[7];
    insertion_sort(nums.data(), nums.size(), [](int32_t a, int32_t b) { return a < b; });
    int idx = binary_search_idx(nums.data(), nums.size(), probe);
    int64_t nsum = fold_left(nums.data(), nums.size(), int64_t{0},
                             [](int64_t acc, int32_t x) { return acc * 7 + x; });

    StaticVec<Record, 16> recs;
    for (uint32_t i = 0; i < 12; i++) {
        recs.push(Record{(i * 7u + 3u) % 12u, static_cast<int32_t>(i * 11 - 40)});
    }
    insertion_sort(recs.data(), recs.size(), [](const Record &a, const Record &b) {
        return a.key != b.key ? a.key < b.key : a.val < b.val;
    });
    uint64_t rsum = fold_left(recs.data(), recs.size(), uint64_t{0}, [](uint64_t acc, const Record &r) {
        return acc * 31u + (static_cast<uint64_t>(r.key) << 8) + static_cast<uint32_t>(r.val + 100);
    });

    std::printf("v12_cpp_templates:idx=%d:nsum=%lld:rsum=%llu\n",
                idx, static_cast<long long>(nsum), static_cast<unsigned long long>(rsum));
    return (idx >= 0 && nums[static_cast<std::size_t>(idx)] == probe) ? 0 : 1;
}
