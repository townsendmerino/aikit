//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

// TestDotW4A8Tile4RowW16_bitIdenticalToTile asserts that unpacking a row once and running the W16 tile
// gives dotW4A8Tile4RowAVX2's four outputs bit for bit, across group counts and full-range nibbles and
// activations (including -128).
func TestDotW4A8Tile4RowW16_bitIdenticalToTile(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewPCG(7, 11))
	for _, nG := range []int{1, 2, 3, 7, 48, 280, 301} {
		K := nG * 32
		actStride := K + 32 // a gap between rows, so a stride bug reads the wrong bytes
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
		dotW4A8Tile4RowAVX2(&act[0], actStride, &packed[0], &scales[0], &want[0], nG)
		w16 := make([]int16, K)
		unpackW4A8RowI16AVX2(&packed[0], &w16[0], nG)
		dotW4A8Tile4RowW16AVX2(&act[0], actStride, &w16[0], &scales[0], &got[0], nG)
		for m := range 4 {
			if math.Float32bits(got[m]) != math.Float32bits(want[m]) {
				t.Fatalf("nGroups=%d row %d: W16 tile %v (%#08x), tile %v (%#08x)", nG, m, got[m], math.Float32bits(got[m]), want[m], math.Float32bits(want[m]))
			}
		}
		// The scratch holds the centred weights: weight 2i is byte i's low nibble minus 8, 2i+1 its high.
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
}
