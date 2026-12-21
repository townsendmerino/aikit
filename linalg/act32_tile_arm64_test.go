//go:build arm64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/half"
)

// tileActs is M rows of K random activations with an outlier per row, and one constant row when M > 2, so the rows differ in scale
// and a mixed-up lane changes bits.
func tileActs(r *rand.Rand, M, K int) []float32 {
	a := make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64()) * float32(1+i/K)
	}
	for m := range M {
		a[m*K+(m*37)%K] = 300
	}
	if M > 2 {
		for k := range K {
			a[2*K+k] = -1
		}
	}
	return a
}

// tileMs reach one tile, every remainder, the panel boundary and several panels.
var tileMs = []int{1, 3, 4, 5, 6, 7, 8, 23, 32, 33, 67}

// TestQ4KTile_matmulBitIdentical asserts that matmulQ4K equals the one-row oracle dotQ4KGo bit for bit on every output, for M below,
// at and past the tile and the panel, odd and even N, K past one q4kDotChunk, and saturated codes, on one worker and on several.
func TestQ4KTile_matmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: every row runs dotQ4KGo here")
	}
	r := rand.New(rand.NewPCG(81, 82))
	for _, nSB := range []int{1, 3, 12, 33} {
		for _, N := range []int{1, 2, 7, 16} {
			for _, M := range tileMs {
				for _, sat := range []bool{false, true} {
					K := nSB * qkK
					nG := K / q4kGroup
					raw := q4kTestRows(r, N, K, sat)
					a := tileActs(r, M, K)
					aq, aS, sums := make([]int8, M*K), make([]float32, M*nG), make([]int32, M*nG)
					QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
					q4kActSums(aq, sums, M, K)
					rb := Q4KRowBytes(K)
					for _, workers := range []int{1, 3} {
						var ws Workspace
						ws.SetWorkers(workers)
						ws.SetThreshold(0)
						got := make([]float32, M*N)
						matmulQ4K(&ws, a, raw, got, M, K, N)
						for m := range M {
							for n := range N {
								want := dotQ4KGo(raw[n*rb:(n+1)*rb], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG], K)
								if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
									t.Fatalf("K=%d N=%d M=%d sat=%v workers=%d m=%d n=%d: %v, oracle %v", K, N, M, sat, workers, m, n, got[m*N+n], want)
								}
							}
						}
					}
				}
			}
		}
	}
}

// TestI8Tile_matmulBitIdentical asserts the same of the per-32 W8A8 matmul and its batched form against dotI8Scaled32Go.
func TestI8Tile_matmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: every row runs dotI8Scaled32Go here")
	}
	r := rand.New(rand.NewPCG(83, 84))
	for _, K := range []int{32, 96, 3072, 8192 + 32} {
		for _, N := range []int{1, 2, 7, 16} {
			for _, M := range tileMs {
				nG := K / 32
				bQ, bS := make([]int8, N*K), make([]float32, N)
				for i := range bQ {
					bQ[i] = int8(r.IntN(255) - 127)
				}
				for n := range bS {
					bS[n] = r.Float32() + 0.01
				}
				a := tileActs(r, M, K)
				aq, aS := make([]int8, M*K), make([]float32, M*nG)
				QuantizeActivationsGroupedInto(aq, aS, a, M, K, 32)
				got, gotB := make([]float32, M*N), [2][]float32{make([]float32, M*N), make([]float32, M*N)}
				var ws Workspace
				ws.SetWorkers(3)
				ws.SetThreshold(0)
				matmulW8A8Grouped(&ws, 32, a, bQ, bS, got, M, K, N)
				matmulW8A8GroupedBatch(&ws, 32, a, []w8a8Op{{BQ: bQ, Scales: bS, Dst: gotB[0], N: N}, {BQ: bQ, Scales: bS, Dst: gotB[1], N: N}}, M, K, 2*N)
				for m := range M {
					for n := range N {
						want := math.Float32bits(dotI8Scaled32Go(aq[m*K:(m+1)*K], bQ[n*K:(n+1)*K], aS[m*nG:(m+1)*nG]) * bS[n])
						for which, v := range []float32{got[m*N+n], gotB[0][m*N+n], gotB[1][m*N+n]} {
							if math.Float32bits(v) != want {
								t.Fatalf("K=%d N=%d M=%d m=%d n=%d output %d: %v, oracle %v", K, N, M, m, n, which, v, math.Float32frombits(want))
							}
						}
					}
				}
			}
		}
	}
}

// TestQ4KRowConsts_matchesGo asserts that the constants kernel gives the products dotQ4KGo forms, over every 6-bit scale and min in
// every position and over the finite half-float exponents of d and dmin.
func TestQ4KRowConsts_matchesGo(t *testing.T) {
	r := rand.New(rand.NewPCG(85, 86))
	const nSB = 64
	for range 200 {
		row := make([]byte, nSB*q4kBlockB)
		for i := range row {
			row[i] = byte(r.Uint32())
		}
		for b := range nSB {
			row[b*q4kBlockB+1] &^= 0x40 // clear an exponent bit: no Inf or NaN
			row[b*q4kBlockB+3] &^= 0x40
		}
		got := make([]float32, 16*nSB)
		q4kRowConstsNEON(&row[0], &got[0], nSB)
		for b := range nSB {
			blk := row[b*q4kBlockB:]
			d, dmin := half.ToF32(u16le(blk[0:])), half.ToF32(u16le(blk[2:]))
			for j := range 8 {
				sc, mn := q4kScaleMin(j, blk[4:16])
				if w := d * float32(sc); math.Float32bits(got[16*b+j]) != math.Float32bits(w) {
					t.Fatalf("block %d scale %d: %v, want %v", b, j, got[16*b+j], w)
				}
				if w := dmin * float32(mn); math.Float32bits(got[16*b+8+j]) != math.Float32bits(w) {
					t.Fatalf("block %d min %d: %v, want %v", b, j, got[16*b+8+j], w)
				}
			}
		}
	}
}

// TestQ5KRowConsts_matchesGo asserts that q5kRowConstsNEON produces the exact products dotQ5KGo forms across 176-byte Q5_K blocks.
func TestQ5KRowConsts_matchesGo(t *testing.T) {
	r := rand.New(rand.NewPCG(87, 88))
	const nSB = 64
	for range 200 {
		row := make([]byte, nSB*q5kBlockB)
		for i := range row {
			row[i] = byte(r.Uint32())
		}
		for b := range nSB {
			row[b*q5kBlockB+1] &^= 0x40
			row[b*q5kBlockB+3] &^= 0x40
		}
		got := make([]float32, 16*nSB)
		q5kRowConstsNEON(&row[0], &got[0], nSB)
		for b := range nSB {
			blk := row[b*q5kBlockB:]
			d, dmin := half.ToF32(u16le(blk[0:])), half.ToF32(u16le(blk[2:]))
			for j := range 8 {
				sc, mn := q4kScaleMin(j, blk[4:16])
				if w := d * float32(sc); math.Float32bits(got[16*b+j]) != math.Float32bits(w) {
					t.Fatalf("block %d scale %d: %v, want %v", b, j, got[16*b+j], w)
				}
				if w := dmin * float32(mn); math.Float32bits(got[16*b+8+j]) != math.Float32bits(w) {
					t.Fatalf("block %d min %d: %v, want %v", b, j, got[16*b+8+j], w)
				}
			}
		}
	}
}

// TestQ56KTile_matmulBitIdentical asserts that matmulQ5K and matmulQ6K equal dotQ5KGo and dotQ6KGo bit for bit on every output,
// for M below, at and past the tile and panel boundaries, odd and even N, K past q4kDotChunk, and random and saturated blocks.
func TestQ56KTile_matmulBitIdentical(t *testing.T) {
	if !cpufeat.HasDotProd {
		t.Skip("no DotProd: every row runs the Go oracle here")
	}
	r := rand.New(rand.NewPCG(89, 90))
	for _, nSB := range []int{1, 3, 12, 33} {
		for _, N := range []int{1, 2, 7, 16} {
			for _, M := range tileMs {
				K := nSB * qkK
				nG := K / q4kGroup
				a := tileActs(r, M, K)
				aq, aS, sums := make([]int8, M*K), make([]float32, M*nG), make([]int32, M*nG)
				QuantizeActivationsGroupedInto(aq, aS, a, M, K, q4kGroup)
				q4kActSums(aq, sums, M, K)
				rb5, rb6 := Q5KRowBytes(K), Q6KRowBytes(K)
				for _, sat := range []bool{false, true} {
					raw5 := q5kTestRows(r, N, K, sat)
					for _, workers := range []int{1, 3} {
						var ws Workspace
						ws.SetWorkers(workers)
						ws.SetThreshold(0)
						got := make([]float32, M*N)
						matmulQ5K(&ws, a, raw5, got, M, K, N)
						for m := range M {
							for n := range N {
								want := dotQ5KGo(raw5[n*rb5:(n+1)*rb5], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], sums[m*nG:(m+1)*nG], K)
								if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
									t.Fatalf("Q5K K=%d N=%d M=%d sat=%v workers=%d m=%d n=%d: %v (%#x), oracle %v (%#x)",
										K, N, M, sat, workers, m, n, got[m*N+n], math.Float32bits(got[m*N+n]), want, math.Float32bits(want))
								}
							}
						}
					}
				}
				for _, sat := range []int{0, 1, 2} {
					raw6 := q6kTestRows(r, N, K, sat)
					for _, workers := range []int{1, 3} {
						var ws Workspace
						ws.SetWorkers(workers)
						ws.SetThreshold(0)
						got := make([]float32, M*N)
						matmulQ6K(&ws, a, raw6, got, M, K, N)
						for m := range M {
							for n := range N {
								want := dotQ6KGo(raw6[n*rb6:(n+1)*rb6], aq[m*K:(m+1)*K], aS[m*nG:(m+1)*nG], K)
								if math.Float32bits(got[m*N+n]) != math.Float32bits(want) {
									t.Fatalf("Q6K K=%d N=%d M=%d sat=%d workers=%d m=%d n=%d: %v (%#x), oracle %v (%#x)",
										K, N, M, sat, workers, m, n, got[m*N+n], math.Float32bits(got[m*N+n]), want, math.Float32bits(want))
								}
							}
						}
					}
				}
			}
		}
	}
}
