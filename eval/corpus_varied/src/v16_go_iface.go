// SPDX-License-Identifier: MIT OR Apache-2.0
// Category: go_iface
package main

import "fmt"

type Transform interface {
	Apply(x int64) int64
	Tag() string
}

type Scale struct{ Factor int64 }
type Bias struct{ Offset int64 }
type XorMask struct{ Mask int64 }
type Clamp struct{ Lo, Hi int64 }

func (s Scale) Apply(x int64) int64   { return x * s.Factor }
func (s Scale) Tag() string           { return "scale" }
func (b Bias) Apply(x int64) int64    { return x + b.Offset }
func (b Bias) Tag() string            { return "bias" }
func (m XorMask) Apply(x int64) int64 { return x ^ m.Mask }
func (m XorMask) Tag() string         { return "xor" }
func (c Clamp) Apply(x int64) int64 {
	if x < c.Lo {
		return c.Lo
	}
	if x > c.Hi {
		return c.Hi
	}
	return x
}
func (c Clamp) Tag() string { return "clamp" }

//go:noinline
func runPipeline(seed int64, steps []Transform) (int64, int) {
	v := seed
	linear := 0
	for _, st := range steps {
		v = st.Apply(v)
		switch st.(type) {
		case Scale, Bias:
			linear++
		}
	}
	return v, linear
}

func main() {
	pipe := []Transform{
		Scale{Factor: 3},
		Bias{Offset: 17},
		XorMask{Mask: 0x5A},
		Clamp{Lo: -100, Hi: 250},
		Scale{Factor: 2},
	}
	var acc int64
	linTotal := 0
	for i := int64(-10); i < 30; i++ {
		out, lin := runPipeline(i*5, pipe)
		acc = acc*7 + out
		linTotal += lin
	}
	fmt.Printf("v16_go_iface:acc=%d:lin=%d:last=%s\n", acc, linTotal, pipe[len(pipe)-1].Tag())
}
