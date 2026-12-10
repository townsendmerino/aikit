//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// tripleFoldRef is the row-triple step blockRows3x4 ran before dotFMA3x4Fold, kept as the kernel's reference: dotFMA3x4
// on each group of four b-rows, and each of its twelve sums put into dst by put (blockRows3x4's own is `+=`).
func tripleFoldRef(a []float32, aStride int, b []float32, bStride, n, groups int, dst []float32, dstStride int,
	dot func(a0, a1, a2, b0, b1, b2, b3 []float32, out *[12]float32), put func(d *float32, sum float32),
) {
	var s [12]float32
	for g := range groups {
		row := func(j int) []float32 { return b[(4*g+j)*bStride:][:n] }
		dot(a[:n], a[aStride:][:n], a[2*aStride:][:n], row(0), row(1), row(2), row(3), &s)
		for r := range 3 {
			for j := range 4 {
				put(&dst[r*dstStride+4*g+j], s[r*4+j])
			}
		}
	}
}

// The dot and the dst update blockRows3x4 has always used, and one wrong form of each.
func dotKernel3x4(a0, a1, a2, b0, b1, b2, b3 []float32, out *[12]float32) {
	dotFMA3x4(&a0[0], &a1[0], &a2[0], &b0[0], &b1[0], &b2[0], &b3[0], len(a0), out)
}

// dotInOrder3x4 adds each dot's products one after another, fused: the terms dotFMA3x4 adds, in another grouping.
func dotInOrder3x4(a0, a1, a2, b0, b1, b2, b3 []float32, out *[12]float32) {
	for r, a := range [3][]float32{a0, a1, a2} {
		for j, b := range [4][]float32{b0, b1, b2, b3} {
			var sum float32
			for k := range a {
				sum = float32(math.FMA(float64(a[k]), float64(b[k]), float64(sum)))
			}
			out[r*4+j] = sum
		}
	}
}
func putAdd(d *float32, sum float32)   { *d += sum }
func putStore(d *float32, sum float32) { *d = sum }

// TestDot3x4Fold_matchesDot3x4ThenAdd holds dotFMA3x4Fold bit-identical to the Go loop it replaced in blockRows3x4:
// dotFMA3x4 on each group of four b-rows, then `dst[j] += sum` for its twelve sums. Every n is a multiple of 4, which is
// the kernel's contract (blockRows3x4 keeps the per-group loop for a span with leftover terms): odd and even counts of
// fours, so both the 8-float pass and the 4-float step run. The rows of a, b and dst are stride apart with a pad, and
// the floats beside each dst row must come back untouched.
//
// Break-it-first (CONTRIBUTING.md): the inputs span 2^-20..2^20, so a reference that adds each dot's products in k order
// must differ somewhere, and dst starts non-zero, so a reference that stores the sum instead of adding it must differ.
func TestDot3x4Fold_matchesDot3x4ThenAdd(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2+FMA on this CPU")
	}
	rng := rand.New(rand.NewPCG(3, 4))
	rv := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32((rng.Float64()*2 - 1) * math.Exp2(float64(rng.IntN(41)-20)))
		}
		return v
	}
	const guard = 3 // floats before the first and after the last dst value that the kernel must leave alone
	cases, orderSeen, storeSeen := 0, 0, 0
	for _, n := range []int{4, 8, 12, 16, 20, 24, 28, 60, 64, 68, 96, 124, 128, 132, 512, 772} {
		for _, groups := range []int{1, 2, 3, 8} {
			for _, pad := range []int{0, 1, 13} {
				aStride, bStride, dstStride := n+pad, n+2*pad, 4*groups+pad
				a := rv(2*aStride + n)
				b := rv((4*groups-1)*bStride + n)
				init := rv(guard + 2*dstStride + 4*groups + guard)
				run := func(fn func(d []float32)) []float32 {
					d := append([]float32(nil), init...)
					fn(d[guard : len(d)-guard])
					return d
				}
				got := run(func(d []float32) {
					dotFMA3x4Fold(&a[0], aStride*4, &b[0], bStride*4, n, groups, &d[0], dstStride*4)
				})
				ref := func(dot func(a0, a1, a2, b0, b1, b2, b3 []float32, out *[12]float32), put func(d *float32, sum float32)) []float32 {
					return run(func(d []float32) { tripleFoldRef(a, aStride, b, bStride, n, groups, d, dstStride, dot, put) })
				}
				differs := func(want []float32) int {
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							return i
						}
					}
					return -1
				}
				cases++
				if i := differs(ref(dotKernel3x4, putAdd)); i >= 0 {
					t.Fatalf("n=%d groups=%d pad=%d: dotFMA3x4Fold differs from dotFMA3x4 and the Go add at flat index %d (three dst rows %d apart, %d floats each, %d guard floats either side)",
						n, groups, pad, i, dstStride, 4*groups, guard)
				}
				if differs(ref(dotInOrder3x4, putAdd)) >= 0 {
					orderSeen++
				}
				if differs(ref(dotKernel3x4, putStore)) >= 0 {
					storeSeen++
				}
			}
		}
	}
	t.Logf("%d cases; a dot added in k order seen on %d, a stored sum on %d", cases, orderSeen, storeSeen)
	if orderSeen == 0 {
		t.Fatal("a reference that adds each dot's products in k order matched on every case: the inputs cannot tell one accumulation order from another")
	}
	if storeSeen == 0 {
		t.Fatal("a reference that stores each sum matched on every case: the inputs cannot tell an add into dst from a store")
	}
}

// blockRows3x4PerGroup is blockRows3x4 as it was before dotFMA3x4Fold: every 4-column group through dotFMA3x4 and the
// Go loop, whatever the span. TestBlockRows3x4_foldMatchesPerGroup holds the dispatcher to it.
func blockRows3x4PerGroup(a, b, dst []float32, i, iEnd, K, N, k0, k4, kSpan, nStart, nEnd int) int {
	if iEnd-i < 3 {
		return i
	}
	nEndAligned4 := nStart + ((nEnd-nStart)/4)*4
	var s [12]float32
	for ; i+2 < iEnd; i += 3 {
		a0, a1, a2 := &a[i*K+k0], &a[(i+1)*K+k0], &a[(i+2)*K+k0]
		n := nStart
		for ; n < nEndAligned4; n += 4 {
			dotFMA3x4(a0, a1, a2, &b[n*K+k0], &b[(n+1)*K+k0], &b[(n+2)*K+k0], &b[(n+3)*K+k0], k4*4, &s)
			for r := range 3 {
				ii := i + r
				for j := range 4 {
					sum := s[r*4+j]
					for k := k4 * 4; k < kSpan; k++ {
						sum += a[ii*K+k0+k] * b[(n+j)*K+k0+k]
					}
					dst[ii*N+n+j] += sum
				}
			}
		}
		for r := range 3 {
			accumRowRange(a, b, dst, i+r, K, N, k0, k4, kSpan, n, nEnd)
		}
	}
	return i
}

// TestBlockRows3x4_foldMatchesPerGroup runs blockRows3x4 the way blockedFill calls it (a row range, a column tile inside
// a wider dst, a k-tile inside a wider K) against the per-group loop it replaced, over spans with and without leftover
// terms, column tiles with 0 to 3 columns past the last group, and 3 to 8 rows. Both the rows consumed and every float
// of dst must match, including the columns and rows outside the tile.
func TestBlockRows3x4_foldMatchesPerGroup(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2+FMA on this CPU")
	}
	rng := rand.New(rand.NewPCG(5, 6))
	rv := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32((rng.Float64()*2 - 1) * math.Exp2(float64(rng.IntN(41)-20)))
		}
		return v
	}
	cases, folded := 0, 0
	for _, kSpan := range []int{1, 3, 4, 5, 8, 12, 63, 64, 66, 96, 128, 131, 512} {
		for _, k0 := range []int{0, 4, 7} {
			for _, cols := range []int{1, 3, 4, 5, 7, 8, 30, 31, 32} {
				for _, rows := range []int{3, 4, 5, 6, 8} {
					K, nStart, M := k0+kSpan+2, 5, rows+2
					N := nStart + cols + 3
					a, b, init := rv(M*K), rv(N*K), rv(M*N)
					got := append([]float32(nil), init...)
					want := append([]float32(nil), init...)
					k4 := kSpan / 4
					gi := blockRows3x4(a, b, got, 1, 1+rows, K, N, k0, k4, kSpan, nStart, nStart+cols)
					wi := blockRows3x4PerGroup(a, b, want, 1, 1+rows, K, N, k0, k4, kSpan, nStart, nStart+cols)
					if gi != wi {
						t.Fatalf("kSpan=%d k0=%d cols=%d rows=%d: consumed rows up to %d, the per-group loop up to %d", kSpan, k0, cols, rows, gi, wi)
					}
					for x := range want {
						if math.Float32bits(got[x]) != math.Float32bits(want[x]) {
							t.Fatalf("kSpan=%d k0=%d cols=%d rows=%d: dst[%d,%d] is %08x, the per-group loop gives %08x",
								kSpan, k0, cols, rows, x/N, x%N, math.Float32bits(got[x]), math.Float32bits(want[x]))
						}
					}
					cases++
					if kSpan%4 == 0 && cols >= 4 {
						folded++
					}
				}
			}
		}
	}
	if folded == 0 || folded == cases {
		t.Fatalf("%d of %d cases take the fold kernel: the grid must hold both kinds", folded, cases)
	}
	t.Logf("%d cases, %d through dotFMA3x4Fold", cases, folded)
}
