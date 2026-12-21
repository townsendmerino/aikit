//go:build arm64

// row4 has no amd64/portable twin (RepackW4A8Row4/repackW4A8Row4Scales live
// only in matmul_w4a8_row4_arm64.go), so this file — which builds row4 test
// data directly rather than going through a gated wrapper — is arm64-only.
// int4Row4Usable/row4Usable are false everywhere off arm64 anyway, so
// nothing here would ever run on another arch.
package linalg

import (
	"math/rand/v2"
	"testing"
)

// TestMatmulBTW4A8Batch_repackedOnlyMatchesCanonical is step 3 of the M-22
// brief: a batch op with W4 nil / Row4 set (w4a8BatchOp's audit M-22 fix)
// must match the canonical batch result bit-for-bit, at both an aligned
// shape (every op's own N%4==0, so the quad-aligned interior covers the
// whole op and canonical() is never actually invoked) and — separately — a
// direct check that a genuinely unaligned edge panics instead of
// dereferencing a nil W4/Scales.
func TestMatmulBTW4A8Batch_repackedOnlyMatchesCanonical(t *testing.T) {
	const group, K = 32, 1536
	if !int4Row4Usable(8, K, group) {
		t.Skip("row4 not usable on this core")
	}
	rng := rand.New(rand.NewPCG(22, 5))
	for _, M := range []int{1, 3, 4, 7, 33} {
		a := mconsistentRand(rng, M*K)
		if M == 7 {
			clear(a[2*K : 3*K]) // exercise aScale == 0 row
		}
		shapes := []int{256, 512}
		var canonOps, repackedOps, repackedF16Ops []w4a8Op
		var wantDst, gotDst, wantF16Dst, gotF16Dst [][]float32
		for _, n := range shapes {
			q4, q4s := quantizeInt4Random(rng, n, K, group)
			wD, gD := make([]float32, M*n), make([]float32, M*n)
			wantDst, gotDst = append(wantDst, wD), append(gotDst, gD)
			canonOps = append(canonOps, w4a8Op{W4: q4, Scales: q4s, Dst: wD, N: n})
			row4, row4s := RepackW4A8Row4(q4, n, K, group), repackW4A8Row4Scales(q4s, n, K, group)
			repackedOps = append(repackedOps, w4a8Op{Row4: row4, Row4Scales: row4s, Dst: gD, N: n})

			wm := QuantizeInt4(mconsistentRand(rng, n*K), n, K, group)
			cq4, cs16, _, _ := wm.Int4F16()
			if !wm.RepackInt4Row4() {
				t.Fatalf("RepackInt4Row4 failed for n=%d", n)
			}
			wfD, gfD := make([]float32, M*n), make([]float32, M*n)
			wantF16Dst, gotF16Dst = append(wantF16Dst, wfD), append(gotF16Dst, gfD)
			MatmulBTW4A8F16Into(&Workspace{}, a, cq4, cs16, wfD, M, K, n, group)
			repackedF16Ops = append(repackedF16Ops, w4a8Op{Row4: wm.q4Row4, Row4ScalesF16: wm.q4Row4Scales16, Dst: gfD, N: n})
		}

		var wsCanon, wsRepacked, wsRepackedF16 Workspace
		matmulBTW4A8Batch(&wsCanon, a, M, K, group, canonOps)
		matmulBTW4A8Batch(&wsRepacked, a, M, K, group, repackedOps)
		matmulBTW4A8Batch(&wsRepackedF16, a, M, K, group, repackedF16Ops)

		for opIdx := range wantDst {
			for i := range wantDst[opIdx] {
				if g, w := gotDst[opIdx][i], wantDst[opIdx][i]; g != w {
					t.Fatalf("M=%d f32 op %d, idx %d: repacked-only batch = %v, canonical batch = %v", M, opIdx, i, g, w)
				}
				if g, w := gotF16Dst[opIdx][i], wantF16Dst[opIdx][i]; g != w {
					t.Fatalf("M=%d f16 op %d, idx %d: repacked-only batch = %v, canonical = %v", M, opIdx, i, g, w)
				}
			}
		}
	}
}

// TestMatmulBTW4A8Batch_repackedOnlyUnalignedEdgePanics is the failure-mode
// half of the M-22 batch fix: a repacked-only op whose requested column
// range straddles a non-quad boundary must panic, naming the op and range,
// rather than dereference w4a8Op.W4 == nil three calls into w4a8Span.
func TestMatmulBTW4A8Batch_repackedOnlyUnalignedEdgePanics(t *testing.T) {
	const group, K = 32, 1536
	if !row4Usable() {
		t.Skip("row4Usable() is false on this core")
	}
	rng := rand.New(rand.NewPCG(22, 6))
	const n = 8 // row4-shaped (N%4==0), but the call below asks for a non-quad-aligned slice
	q4, q4s := quantizeInt4Random(rng, n, K, group)
	row4, row4s := RepackW4A8Row4(q4, n, K, group), repackW4A8Row4Scales(q4s, n, K, group)

	aq := make([]int8, K)
	aScales := []float32{1}
	dst := make([]float32, n)
	op := w4a8Op{Row4: row4, Row4Scales: row4s, Dst: dst, N: n}
	nGroups, bpr := groupsFor(K, group)

	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected a panic: columns [1,3) straddle a quad boundary with no canonical fallback")
		}
		t.Logf("panicked as expected: %v", r)
	}()
	// [1,3) is not quad-aligned (quads are [0,4), [4,8)) and op.W4 is nil —
	// this must panic, not silently read op.W4[...] as a zero-length slice.
	w4a8BatchOp(aq, nil, aScales, op, 1, K, group, nGroups, bpr, 1, 3)
}
