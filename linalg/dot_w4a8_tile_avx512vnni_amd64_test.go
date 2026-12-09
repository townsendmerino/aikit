//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// w4a8VNNITileCase is one tile input: sixteen activation rows K apart, one canonical int4 weight row and its
// group scales. fill picks the activation and packed-byte values: random full range, or the extremes that
// maximize a lane partial's magnitude in each sign.
func w4a8VNNITileCase(r *rand.Rand, nG int, fill string) (act []int8, packed []byte, scales []float32) {
	K := nG * 32
	act = make([]int8, 16*K)
	packed = make([]byte, K/2)
	scales = make([]float32, nG)
	for i := range act {
		switch fill {
		case "min":
			act[i] = -128
		case "max":
			act[i] = 127
		default:
			act[i] = int8(r.IntN(256) - 128)
		}
	}
	for i := range packed {
		switch fill {
		case "min":
			packed[i] = 0x00 // both nibbles 0: weight -8
		case "max":
			packed[i] = 0xFF // both nibbles 15: weight 7
		default:
			packed[i] = byte(r.IntN(256))
		}
	}
	for i := range scales {
		scales[i] = float32(r.NormFloat64()) * 0.01
	}
	return act, packed, scales
}

// TestDotW4A8TileVNNI_bitIdenticalToFold asserts that dotW4A8Tile8RowVNNI and dotW4A8Tile16PairVNNI give, for
// every activation row, dotW4A8FoldAVX512VNNI's output bit for bit, across group counts, full-range nibbles and
// activations, and the all-(-128)·(-8) and all-127·7 extremes; that packW4A8Tile16 writes the layout the pair
// kernel reads; and, break-it-first, that one changed activation moves its own row's output alone and one changed
// weight nibble moves every row's.
func TestDotW4A8TileVNNI_bitIdenticalToFold(t *testing.T) {
	if !cpufeat.HasAVX512VNNIVL {
		t.Skip("no AVX-512 VNNI+VL")
	}
	r := rand.New(rand.NewPCG(7, 13))
	for _, nG := range []int{1, 2, 3, 7, 48, 280, 301} {
		for _, fill := range []string{"random", "min", "max"} {
			K := nG * 32
			act, packed, scales := w4a8VNNITileCase(r, nG, fill)
			var want [16]float32
			for m := range 16 {
				want[m] = dotW4A8FoldAVX512VNNI(&act[m*K], &packed[0], &scales[0], nG)
			}

			// The eight-row kernel, on rows spread a non-contiguous stride apart so an indexing slip reads
			// the wrong bytes.
			stride := K + 32
			spread := make([]int8, 8*stride)
			for m := range 8 {
				copy(spread[m*stride:], act[(m+8)*K:(m+9)*K])
			}
			var got8 [8]float32
			dotW4A8Tile8RowVNNI(&spread[0], stride, &packed[0], &scales[0], &got8[0], nG)
			for m := range 8 {
				if math.Float32bits(got8[m]) != math.Float32bits(want[m+8]) {
					t.Fatalf("nGroups=%d %s row %d: eight-row tile %v (%#08x), fold %v (%#08x)", nG, fill, m, got8[m], math.Float32bits(got8[m]), want[m+8], math.Float32bits(want[m+8]))
				}
			}

			tile := make([]byte, nG*w4a8VNNITileBytes)
			packW4A8Tile16(tile, act, K, nG)
			for g := range nG {
				for m := range 16 {
					for k := range 32 {
						cell := g*w4a8VNNITileBytes + (m/2)*64 + (m%2)*32 + k
						if w := byte(act[m*K+g*32+k]) ^ 0x80; tile[cell] != w {
							t.Fatalf("nGroups=%d %s: packed tile group %d row %d byte %d is %#02x, want %#02x", nG, fill, g, m, k, tile[cell], w)
						}
					}
				}
			}
			var got16 [16]float32
			dotW4A8Tile16PairVNNI(&tile[0], &packed[0], &scales[0], &got16[0], nG)
			for m := range 16 {
				if math.Float32bits(got16[m]) != math.Float32bits(want[m]) {
					t.Fatalf("nGroups=%d %s row %d: pair tile %v (%#08x), fold %v (%#08x)", nG, fill, m, got16[m], math.Float32bits(got16[m]), want[m], math.Float32bits(want[m]))
				}
			}
		}
	}

	// break-it-first, on inputs where every product is non-zero.
	const nG = 4
	const K = nG * 32
	act := make([]int8, 16*K)
	for i := range act {
		act[i] = 3
	}
	packed := make([]byte, K/2)
	for i := range packed {
		packed[i] = 0x99
	}
	scales := []float32{0.5, 0.25, 0.75, 1.0}
	run := func() (out8 [8]float32, out16 [16]float32) {
		tile := make([]byte, nG*w4a8VNNITileBytes)
		packW4A8Tile16(tile, act, K, nG)
		dotW4A8Tile8RowVNNI(&act[0], K, &packed[0], &scales[0], &out8[0], nG)
		dotW4A8Tile16PairVNNI(&tile[0], &packed[0], &scales[0], &out16[0], nG)
		return out8, out16
	}
	clean8, clean16 := run()
	const row = 5
	act[row*K+70]++
	one8, one16 := run()
	act[row*K+70]--
	for m := range 16 {
		if moved := clean16[m] != one16[m]; moved != (m == row) {
			t.Fatalf("break-it-first: pair tile row %d moved=%v after row %d's activation changed", m, moved, row)
		}
		if m < 8 {
			if moved := clean8[m] != one8[m]; moved != (m == row) {
				t.Fatalf("break-it-first: eight-row tile row %d moved=%v after row %d's activation changed", m, moved, row)
			}
		}
	}
	packed[35] ^= 0x10
	w8, w16 := run()
	for m := range 16 {
		if clean16[m] == w16[m] || (m < 8 && clean8[m] == w8[m]) {
			t.Fatalf("break-it-first: row %d output did not move when a weight nibble was changed", m)
		}
	}
}

// TestW4A8TileRowsVNNI_bitIdenticalToPerRow asserts that w4a8Span, which hands an AVX-512 VNNI core's leading
// rows to w4a8TileRowsVNNI, writes exactly what the per-row w4a8SpanRows writes: across batch sizes on both sides
// of the sixteen-row and eight-row tiles, a ragged final group, a weight matrix of more than one
// w4a8VNNIBlockBytes block, a zero activation scale in a tiled row and in a leftover row, and a column sub-range
// that leaves the rest of dst untouched.
func TestW4A8TileRowsVNNI_bitIdenticalToPerRow(t *testing.T) {
	if !cpufeat.HasAVX512VNNIVL {
		t.Skip("no AVX-512 VNNI+VL")
	}
	const group = 32
	r := rand.New(rand.NewPCG(11, 17))
	shapes := []struct{ K, N int }{
		{32, 5},
		{100, 9},    // three full groups and a four-wide ragged tail
		{896, 130},  // one block
		{4864, 250}, // 2432 bytes a row: three blocks
	}
	for _, sh := range shapes {
		K, N := sh.K, sh.N
		nGroups, bpr := groupsFor(K, group)
		if sh.K == 4864 && N*bpr <= 2*w4a8VNNIBlockBytes {
			t.Fatalf("K=%d N=%d spans %d bytes, not more than two blocks of %d", K, N, N*bpr, w4a8VNNIBlockBytes)
		}
		w4 := make([]byte, N*bpr)
		for i := range w4 {
			w4[i] = byte(r.IntN(256))
		}
		wScales := make([]float32, N*nGroups)
		for i := range wScales {
			wScales[i] = float32(r.NormFloat64()) * 0.01
		}
		for _, M := range []int{7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48} {
			aq := make([]int8, M*K)
			for i := range aq {
				aq[i] = int8(r.IntN(256) - 128)
			}
			aScales := make([]float32, M)
			for i := range aScales {
				aScales[i] = 0.001 + r.Float32()
			}
			aScales[3] = 0   // tiled whenever M >= 8
			aScales[M-1] = 0 // a leftover row at M%8 != 0
			j0, j1 := 0, N
			if N > 4 {
				j0, j1 = 1, N-2
			}
			const untouched = float32(-7)
			want := make([]float32, M*N)
			got := make([]float32, M*N)
			for i := range want {
				want[i], got[i] = untouched, untouched
			}
			w4a8SpanRows(aq, aScales, w4, wScales, want, K, N, group, nGroups, bpr, 0, M, j0, j1)
			if n := w4a8TileRows(aq, aScales, w4, wScales, make([]float32, M*N), M, K, N, group, nGroups, bpr, j0, j1); n != M&^7 {
				t.Fatalf("K=%d N=%d M=%d: w4a8TileRows took %d rows, want %d", K, N, M, n, M&^7)
			}
			w4a8Span(aq, aScales, w4, wScales, got, M, K, N, group, nGroups, bpr, j0, j1)
			for i := range M {
				for j := range N {
					g, w := got[i*N+j], want[i*N+j]
					if math.Float32bits(g) != math.Float32bits(w) {
						t.Fatalf("K=%d N=%d M=%d: out[%d,%d] tiled %v (%#08x), per-row %v (%#08x)", K, N, M, i, j, g, math.Float32bits(g), w, math.Float32bits(w))
					}
					if (j < j0 || j >= j1) && g != untouched {
						t.Fatalf("K=%d N=%d M=%d: out[%d,%d] outside columns [%d,%d) was written", K, N, M, i, j, j0, j1)
					}
				}
			}
		}
	}
}
