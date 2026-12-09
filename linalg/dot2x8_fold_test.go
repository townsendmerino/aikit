package linalg

import (
	"math"
	"math/rand/v2"
	"testing"
)

// pairFoldRef is the row-pair step blockedFill ran before dot2x8Fold, kept as the kernel's reference: Dot2x8 on each group
// of eight b-rows, each dot's four lane sums folded by fold, the n%4 leftover terms added in k order by tail, and the
// total added into dst.
func pairFoldRef(a0, a1, b []float32, bStride, n, groups int, dst0, dst1 []float32,
	fold func(l0, l1, l2, l3 float32) float32, tail func(sum, a, b float32) float32,
) {
	var s [64]float32
	as := [2][]float32{a0, a1}
	ds := [2][]float32{dst0, dst1}
	for g := range groups {
		row := func(j int) *float32 { return &b[(g*8+j)*bStride] }
		Dot2x8(&a0[0], &a1[0], row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7), n/4, &s)
		for r := range 2 {
			for j := range 8 {
				sum := fold(s[r*32+j*4], s[r*32+j*4+1], s[r*32+j*4+2], s[r*32+j*4+3])
				for k := n / 4 * 4; k < n; k++ {
					sum = tail(sum, as[r][k], b[(g*8+j)*bStride+k])
				}
				ds[r][g*8+j] += sum
			}
		}
	}
}

// The fold and the leftover step blockedFill has always used, and one wrong form of each.
func foldLeft(l0, l1, l2, l3 float32) float32  { return l0 + l1 + l2 + l3 }
func foldPairs(l0, l1, l2, l3 float32) float32 { return (l0 + l2) + (l1 + l3) }
func tailFused(sum, a, b float32) float32      { return sum + a*b } // one fused multiply-add where the arch has it
func tailRounded(sum, a, b float32) float32    { return sum + float32(a*b) }

// TestDot2x8Fold_matchesDot2x8ThenFold holds dot2x8Fold, on arm64 the dotNEON2x8Fold kernel, bit-identical to the Go
// loop it replaced in blockedFill: same lane sums, same fold order, the same fused leftover terms, the same dst update.
// The inputs span 2^-20..2^20 so a reordered fold or an unfused leftover term changes low bits, and the test checks that
// they would: where the kernel exists, a reference with the lanes folded in pairs must differ somewhere, and so must one
// whose leftover products are rounded before they are added (break-it-first, CONTRIBUTING.md).
func TestDot2x8Fold_matchesDot2x8ThenFold(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 8))
	rv := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32((rng.Float64()*2 - 1) * math.Exp2(float64(rng.IntN(41)-20)))
		}
		return v
	}
	const guard = 3 // floats before and after each dst that the kernel must leave alone
	cases, foldSeen, tailSeen := 0, 0, 0
	for _, n := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 60, 63, 64, 65, 96, 127, 128, 130, 512, 771} {
		for _, groups := range []int{1, 2, 3, 4} {
			for _, pad := range []int{0, 1, 13} {
				stride := n + pad
				a0, a1 := rv(n), rv(n)
				b := rv((8*groups-1)*stride + n)
				init0, init1 := rv(8*groups+2*guard), rv(8*groups+2*guard)
				run := func(fn func(d0, d1 []float32)) (d0, d1 []float32) {
					d0, d1 = append([]float32(nil), init0...), append([]float32(nil), init1...)
					fn(d0[guard:guard+8*groups], d1[guard:guard+8*groups])
					return d0, d1
				}
				got0, got1 := run(func(d0, d1 []float32) {
					dot2x8Fold(&a0[0], &a1[0], &b[0], stride, n, groups, &d0[0], &d1[0])
				})
				ref := func(fold func(l0, l1, l2, l3 float32) float32, tail func(sum, a, b float32) float32) (d0, d1 []float32) {
					return run(func(d0, d1 []float32) { pairFoldRef(a0, a1, b, stride, n, groups, d0, d1, fold, tail) })
				}
				differs := func(w0, w1 []float32) int {
					for i := range w0 {
						if math.Float32bits(got0[i]) != math.Float32bits(w0[i]) {
							return i
						}
						if math.Float32bits(got1[i]) != math.Float32bits(w1[i]) {
							return len(w0) + i
						}
					}
					return -1
				}
				cases++
				if i := differs(ref(foldLeft, tailFused)); i >= 0 {
					t.Fatalf("n=%d groups=%d stride=%d: dot2x8Fold differs from Dot2x8 and the Go fold at flat index %d (each dst is %d floats, with %d guard floats either side)",
						n, groups, stride, i, 8*groups, guard)
				}
				if n >= 4 && differs(ref(foldPairs, tailFused)) >= 0 {
					foldSeen++
				}
				if n%4 != 0 && differs(ref(foldLeft, tailRounded)) >= 0 {
					tailSeen++
				}
			}
		}
	}
	t.Logf("%d cases; a pairwise fold seen on %d, a rounded leftover product on %d", cases, foldSeen, tailSeen)
	if !has2x8Kernel {
		// Without the kernel dot2x8Fold is the reference loop itself over the portable Dot2x8, which fills one lane
		// of four and leaves the leftover step to the compiler: neither wrong form can differ from it.
		return
	}
	if foldSeen == 0 {
		t.Fatal("a reference that folds the lanes in pairs matched on every case: the inputs cannot tell one fold order from another")
	}
	if tailSeen == 0 {
		t.Fatal("a reference whose leftover products are rounded before the add matched on every case: the inputs cannot tell a fused leftover term from an unfused one")
	}
}
