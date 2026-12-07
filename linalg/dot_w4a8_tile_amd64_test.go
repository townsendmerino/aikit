//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// TestDotW4A8Tile4RowW16_bitIdenticalToFold asserts that unpacking a canonical int4 weight row once with
// unpackW4A8RowI16AVX2 and running dotW4A8Tile4RowW16AVX2 gives four independent dotW4A8FoldAVX2 calls bit
// for bit across group counts and full-range nibbles and activations (including -128), plus break-it-first
// checks on both the unpacked weights and the row stride.
func TestDotW4A8Tile4RowW16_bitIdenticalToFold(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewPCG(7, 11))
	for _, nG := range []int{1, 2, 3, 7, 48, 280, 301} {
		K := nG * 32
		actStride := K + 32 // non-contiguous stride so an indexing slip reads the wrong bytes
		act := make([]int8, 4*actStride)
		for i := range act {
			act[i] = int8(r.IntN(256) - 128)
		}
		packed := make([]byte, K/2)
		for i := range packed {
			packed[i] = byte(r.IntN(256))
		}
		scales := make([]float32, nG)
		for i := range scales {
			scales[i] = float32(r.NormFloat64()) * 0.01
		}
		var want, got [4]float32
		for m := range 4 {
			want[m] = dotW4A8FoldAVX2(&act[m*actStride], &packed[0], &scales[0], nG)
		}
		w16 := make([]int16, K)
		unpackW4A8RowI16AVX2(&packed[0], &w16[0], nG)
		dotW4A8Tile4RowW16AVX2(&act[0], actStride, &w16[0], &scales[0], &got[0], nG)
		for m := range 4 {
			if math.Float32bits(got[m]) != math.Float32bits(want[m]) {
				t.Fatalf("nGroups=%d row %d: W16 tile %v (%#08x), fold %v (%#08x)", nG, m, got[m], math.Float32bits(got[m]), want[m], math.Float32bits(want[m]))
			}
		}
		for g := range nG {
			for k := range 32 {
				b := packed[g*16+k/2]
				nib := int16(b & 0x0F)
				if k&1 == 1 {
					nib = int16(b >> 4)
				}
				if w16[g*32+k] != nib-8 {
					t.Fatalf("nGroups=%d group %d weight %d: scratch %d, want %d", nG, g, k, w16[g*32+k], nib-8)
				}
			}
		}
	}

	// break-it-first: perturbing one unpacked weight lane must change all four non-zero-activation outputs.
	const nG = 4
	const K = nG * 32
	act := make([]int8, 4*K)
	for i := range act {
		act[i] = 3
	}
	packed := make([]byte, K/2)
	for i := range packed {
		packed[i] = 0x99
	}
	scales := []float32{0.5, 0.25, 0.75, 1.0}
	w16 := make([]int16, K)
	unpackW4A8RowI16AVX2(&packed[0], &w16[0], nG)
	var clean, perturbed [4]float32
	dotW4A8Tile4RowW16AVX2(&act[0], K, &w16[0], &scales[0], &clean[0], nG)
	w16[17] += 1
	dotW4A8Tile4RowW16AVX2(&act[0], K, &w16[0], &scales[0], &perturbed[0], nG)
	for m := range 4 {
		if math.Float32bits(clean[m]) == math.Float32bits(perturbed[m]) {
			t.Fatalf("break-it-first: row %d output did not move when unpacked weight was perturbed", m)
		}
	}
}
