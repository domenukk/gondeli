// SPDX-License-Identifier: MIT OR Apache-2.0
// Category: go_slices
package main

import (
	"fmt"
	"sort"
)

type entry struct {
	name  string
	count int
	score int
}

//go:noinline
func tally(words []string) map[string]int {
	counts := make(map[string]int, len(words))
	for _, w := range words {
		counts[w]++
	}
	return counts
}

//go:noinline
func rankEntries(counts map[string]int) []entry {
	keys := make([]string, 0, len(counts))
	for k := range counts {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]entry, 0, len(keys))
	for _, k := range keys {
		c := counts[k]
		out = append(out, entry{name: k, count: c, score: c*len(k)*17 + int(k[0])})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].score != out[j].score {
			return out[i].score > out[j].score
		}
		return out[i].name < out[j].name
	})
	return out
}

func main() {
	words := []string{
		"delta", "alpha", "gamma", "alpha", "beta", "gamma", "alpha",
		"epsilon", "beta", "delta", "zeta", "gamma", "alpha",
	}
	counts := tally(words)
	ranked := rankEntries(counts)
	var digest uint64 = 1469598103934665603
	for _, e := range ranked {
		digest ^= uint64(e.score)
		digest *= 1099511628211
		fmt.Printf("%s=%d:%d ", e.name, e.count, e.score)
	}
	fmt.Printf("\nv15_go_slices:%016x\n", digest)
}
