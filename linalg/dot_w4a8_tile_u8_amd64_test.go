//go:build amd64

package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// u8Elem is the group element that byte p of a lane-ordered group holds (bytes 4i..4i+3 are elements 2i, 2i+1,
// 16+2i, 17+2i), written out from the lane definition of the int16 tile rather than from the kernels' shuffles.
func u8Elem(p int) int {
	return [4]int{0, 1, 16, 17}[p%4] + 2*(p/4)
}

// u8Weights decodes a canonical packed row to centred int8 weights in element order.
func u8Weights(packed []byte, K int) []int8 {
	w := make([]int8, K)
	for k := range K {
		b := packed[k/2]
		nib := b & 0x0F
		if k&1 == 1 {
			nib = b >> 4
		}
		w[k] = int8(nib) - 8
	}
	return w
}

// u8Data is a deterministic dataset for the kernel tests: mode 0 random, 1 the extreme products (activations
// -128 against weights -8 on one half and 127 against 7 on the other), 2 all-minimum activations against
// all-minimum weights, 3 all-maximum activations against minimum weights.
func u8Data(r *rand.Rand, nG, mode int) (act []int8, packed []byte, scales []float32) {
	K := nG * 32
	act = make([]int8, 4*K)
	packed = make([]byte, K/2)
	switch mode {
	case 0:
		for i := range act {
			act[i] = int8(r.IntN(256) - 128)
		}
		for i := range packed {
			packed[i] = byte(r.IntN(256))
		}
	case 1:
		for i := range act {
			act[i] = -128
			if i%2 == 1 {
				act[i] = 127
			}
		}
		for i := range packed {
			packed[i] = 0x70 // element 2i: nibble 0 (weight -8), element 2i+1: nibble 7 (weight -1)
			if i%2 == 1 {
				packed[i] = 0xF8 // nibble 8 (weight 0) and nibble 15 (weight 7)
			}
		}
	case 2:
		for i := range act {
			act[i] = -128
		}
		// packed stays 0x00: every weight -8
	case 3:
		for i := range act {
			act[i] = 127
		}
		for i := range packed {
			packed[i] = 0xFF // every weight 7
		}
	}
	scales = make([]float32, nG)
	for i := range scales {
		scales[i] = float32(r.NormFloat64()) * 0.01
	}
	return
}

func u8Run(act []int8, packed []byte, scales []float32, nG int, actStride int) (got [4]float32, w8 []int8, corr []int32, au []uint8) {
	K := nG * 32
	w8 = make([]int8, K)
	corr = make([]int32, nG*8)
	unpackW4A8RowU8AVX2(&packed[0], &w8[0], &corr[0], nG)
	au = make([]uint8, 4*K)
	for m := range 4 {
		permuteActU8AVX2(&act[m*actStride], &au[m*K], nG)
	}
	dotW4A8Tile4RowU8AVX2(&au[0], K, &w8[0], &corr[0], &scales[0], &got[0], nG)
	return
}

// TestDotW4A8Tile4RowU8_bitIdentical holds the VPMADDUBSW tile to four dotW4A8FoldAVX2 calls, bit for bit, over
// group counts (including the shapes that leave a short tail in every unrolled loop) and over data that
// drives every product to its extreme, then checks the unpacked scratch against a scalar decode, and breaks
// each input in turn to show the comparison can fail.
func TestDotW4A8Tile4RowU8_bitIdentical(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewPCG(5, 9))
	for _, nG := range []int{1, 2, 3, 4, 5, 7, 8, 9, 48, 140, 280, 301} {
		for mode := range 4 {
			t.Run(fmt.Sprintf("G%d/mode%d", nG, mode), func(t *testing.T) {
				K := nG * 32
				act, packed, scales := u8Data(r, nG, mode)
				var want [4]float32
				for m := range 4 {
					want[m] = dotW4A8FoldAVX2(&act[m*K], &packed[0], &scales[0], nG)
				}
				got, w8, corr, au := u8Run(act, packed, scales, nG, K)
				for m := range 4 {
					if math.Float32bits(got[m]) != math.Float32bits(want[m]) {
						t.Fatalf("row %d: U8 tile %v (%#08x), fold %v (%#08x)", m, got[m], math.Float32bits(got[m]), want[m], math.Float32bits(want[m]))
					}
				}
				w := u8Weights(packed, K)
				for g := range nG {
					for p := range 32 {
						if w8[g*32+p] != w[g*32+u8Elem(p)] {
							t.Fatalf("group %d byte %d: w8 %d, want %d", g, p, w8[g*32+p], w[g*32+u8Elem(p)])
						}
						for m := range 4 {
							if au[m*K+g*32+p] != uint8(act[m*K+g*32+u8Elem(p)])^0x80 {
								t.Fatalf("row %d group %d byte %d: permuted activation %d, want %d", m, g, p, au[m*K+g*32+p], uint8(act[m*K+g*32+u8Elem(p)])^0x80)
							}
						}
					}
					for l := range 8 {
						var c int32
						for q := range 4 {
							c += 128 * int32(w8[g*32+4*l+q])
						}
						if corr[g*8+l] != c {
							t.Fatalf("group %d lane %d: corr %d, want %d", g, l, corr[g*8+l], c)
						}
					}
				}
				if mode != 0 {
					return
				}
				// break-it-first: any one input moved must move the output of the rows that see it.
				moved := func(name string, f func(act []int8, w8 []int8, corr []int32, au []uint8)) {
					a2, w2, c2, u2 := append([]int8(nil), act...), append([]int8(nil), w8...), append([]int32(nil), corr...), append([]uint8(nil), au...)
					f(a2, w2, c2, u2)
					var out [4]float32
					dotW4A8Tile4RowU8AVX2(&u2[0], K, &w2[0], &c2[0], &scales[0], &out[0], nG)
					same := 0
					for m := range 4 {
						if math.Float32bits(out[m]) == math.Float32bits(got[m]) {
							same++
						}
					}
					if same == 4 {
						t.Fatalf("break-it-first %s: no output moved", name)
					}
				}
				moved("corr lane", func(_ []int8, _ []int8, c []int32, _ []uint8) { c[(nG-1)*8+3] += 128 })
				moved("weight byte", func(_ []int8, w []int8, _ []int32, _ []uint8) { w[K-1]++ })
				moved("activation byte", func(_ []int8, _ []int8, _ []int32, u []uint8) {
					for p := range 32 {
						u[K-32+p] ^= 0x40
					}
				})
			})
		}
	}
}

// TestDotW4A8Tile4RowU8_rowStride holds the tile to the rows it is told, with the permuted rows actStride apart
// and the first and last rows distinct, so an addressing slip reads a different row.
func TestDotW4A8Tile4RowU8_rowStride(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	r := rand.New(rand.NewPCG(8, 2))
	const nG = 6
	K := nG * 32
	act, packed, scales := u8Data(r, nG, 0)
	stride := K + 96
	padded := make([]uint8, 3*stride+K)
	for m := range 4 {
		permuteActU8AVX2(&act[m*K], &padded[m*stride], nG)
	}
	w8 := make([]int8, K)
	corr := make([]int32, nG*8)
	unpackW4A8RowU8AVX2(&packed[0], &w8[0], &corr[0], nG)
	var got [4]float32
	dotW4A8Tile4RowU8AVX2(&padded[0], stride, &w8[0], &corr[0], &scales[0], &got[0], nG)
	for m := range 4 {
		want := dotW4A8FoldAVX2(&act[m*K], &packed[0], &scales[0], nG)
		if math.Float32bits(got[m]) != math.Float32bits(want) {
			t.Fatalf("row %d: %v, want %v", m, got[m], want)
		}
	}
}

// TestU8Tile_noInt16Saturation is the exactness argument of dot_w4a8_tile_u8_amd64.s run over every operand:
// VPMADDUBSW saturates its int16 pair sums, so the largest and smallest pair sum of an unsigned activation byte
// (0..255) against a centred weight (-8..7) must stay inside int16, and the int32 lane after the correction must
// equal the signed dot product for every four-byte combination at the extremes.
func TestU8Tile_noInt16Saturation(t *testing.T) {
	lo, hi := math.MaxInt32, math.MinInt32
	for a0 := range 256 {
		for a1 := range 256 {
			for w0 := -8; w0 <= 7; w0++ {
				for w1 := -8; w1 <= 7; w1++ {
					s := a0*w0 + a1*w1
					lo, hi = min(lo, s), max(hi, s)
				}
			}
		}
	}
	if lo < math.MinInt16 || hi > math.MaxInt16 {
		t.Fatalf("pair sums span [%d, %d], outside int16: VPMADDUBSW would saturate", lo, hi)
	}
	if lo != 2*255*-8 || hi != 2*255*7 {
		t.Fatalf("pair sums span [%d, %d], want [-4080, 3570]", lo, hi)
	}
	// the identity the correction relies on, over the signed activation range.
	for a := -128; a <= 127; a++ {
		for w := -8; w <= 7; w++ {
			if (a+128)*w-128*w != a*w {
				t.Fatalf("a=%d w=%d: offset identity fails", a, w)
			}
		}
	}
}

// BenchmarkDotW4A8Tile4RowU8 is the inner loop alone, operands cache-resident: one weight row against four
// activation rows.
func BenchmarkDotW4A8Tile4RowU8(b *testing.B) {
	if !cpufeat.HasAVX2 {
		b.Skip("no AVX2")
	}
	r := rand.New(rand.NewPCG(5, 9))
	for _, nG := range []int{48, 140, 280} {
		K := nG * 32
		act, packed, scales := u8Data(r, nG, 0)
		var out [4]float32
		_, w8, corr, au := u8Run(act, packed, scales, nG, K)
		macs := float64(4 * K)
		b.Run(fmt.Sprintf("G%d", nG), func(b *testing.B) {
			for b.Loop() {
				dotW4A8Tile4RowU8AVX2(&au[0], K, &w8[0], &corr[0], &scales[0], &out[0], nG)
			}
			b.ReportMetric(macs*float64(b.N)/float64(b.Elapsed().Nanoseconds()), "GMAC/s")
		})
	}
}
