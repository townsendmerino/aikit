//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// TestDotW4A8Row4Tile4x4I8_bitIdenticalToSplitHalf4Row asserts that unpacking a row4 quad once and running
// the tile gives, for each activation row, dotW4A8SplitHalf4Row's four outputs bit for bit, across group
// counts and full-range nibbles and activations, and that the scratch holds each row's centred weights in
// the documented order.
func TestDotW4A8Row4Tile4x4I8_bitIdenticalToSplitHalf4Row(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd")
	}
	r := rand.New(rand.NewPCG(7, 13))
	for _, nG := range []int{1, 2, 3, 7, 48, 280, 301} {
		K := nG * 32
		actStride := K + 32 // a gap between rows, so a stride bug reads the wrong bytes
		act := make([]int8, 4*actStride)
		for i := range act {
			act[i] = int8(r.IntN(255) - 127)
		}
		packed4 := make([]byte, 4*K/2)
		for i := range packed4 {
			packed4[i] = byte(r.IntN(256))
		}
		scales4 := make([]float32, 4*nG)
		for i := range scales4 {
			scales4[i] = float32(r.NormFloat64()) * 0.01
		}
		var want, got [16]float32
		for m := range 4 {
			dotW4A8SplitHalf4Row(&act[m*actStride], &packed4[0], &scales4[0], &want[m*4], nG)
		}
		w8 := make([]int8, 128*nG)
		unpackW4A8Row4QuadI8(&packed4[0], &w8[0], nG)
		dotW4A8Row4Tile4x4I8(&act[0], actStride, &w8[0], &scales4[0], &got[0], nG)
		for o := range 16 {
			if math.Float32bits(got[o]) != math.Float32bits(want[o]) {
				t.Fatalf("nGroups=%d output %d: tile %v (%#08x), dotW4A8SplitHalf4Row %v (%#08x)", nG, o, got[o], math.Float32bits(got[o]), want[o], math.Float32bits(want[o]))
			}
		}
		// Row r of group g: its 16 packed bytes sit at packed4[g*64+r*16:]; low nibbles are weights 0..15,
		// high nibbles 16..31, each minus 8.
		for g := range nG {
			for row := range 4 {
				for k := range 32 {
					b := packed4[g*64+row*16+k%16]
					nib := int8(b & 0x0F)
					if k >= 16 {
						nib = int8(b >> 4)
					}
					if got := w8[g*128+row*32+k]; got != nib-8 {
						t.Fatalf("nGroups=%d group %d row %d weight %d: scratch %d, want %d", nG, g, row, k, got, nib-8)
					}
				}
			}
		}
	}
}
