package linalg

import (
	"math"
	"math/rand/v2"
	"testing"
)

func w8a8PairData(M, K, N int, seed uint64) (a []float32, bQ []int8, bS []float32) {
	r := rand.New(rand.NewPCG(seed, 99))
	a = make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	bQ = make([]int8, N*K)
	for i := range bQ {
		bQ[i] = int8(r.IntN(255) - 127)
	}
	bS = make([]float32, N)
	for i := range bS {
		bS[i] = 0.01 + float32(r.Float64())*0.01
	}
	return
}

func firstBitDiff(got, want []float32) int {
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			return i
		}
	}
	return -1
}

// TestW8A8GroupedBatch_bitIdenticalToPerOpAtEveryWidth: under per-32 activation scales, each op of a batch must give the
// bits of its own serial matmulBTW8A8Into call, at every worker count. The batch fan-out shards the CONCATENATED column
// space at multiples of 8, so after an op with odd N the next op's shards start on odd local columns. On amd64 the
// grouped span pairs columns through a two-column kernel whose bits differ from the one-column kernel's for K >= 64; a
// span that paired from its own first column instead of from column 0 gave a column the other kernel's bits.
func TestW8A8GroupedBatch_bitIdenticalToPerOpAtEveryWidth(t *testing.T) {
	const M, K = 1, 896
	for _, ns := range [][2]int{{7, 64}, {151, 896}, {9, 9}, {8, 64}, {3, 17}} {
		N0, N1 := ns[0], ns[1]
		a, bQ0, bS0 := w8a8PairData(M, K, N0, 11)
		_, bQ1, bS1 := w8a8PairData(M, K, N1, 12)
		var ref Workspace
		ref.SetActQuantGroup(32)
		want0 := make([]float32, M*N0)
		want1 := make([]float32, M*N1)
		matmulBTW8A8Into(&ref, a, bQ0, bS0, want0, M, K, N0)
		matmulBTW8A8Into(&ref, a, bQ1, bS1, want1, M, K, N1)
		for _, workers := range []int{1, 2, 3, 4, 8} {
			var ws Workspace
			ws.SetActQuantGroup(32)
			ws.SetThreshold(0)
			ws.SetWorkers(workers)
			d0 := make([]float32, M*N0)
			d1 := make([]float32, M*N1)
			matmulBTW8A8Batch(&ws, a, M, K, []w8a8Op{{BQ: bQ0, Scales: bS0, Dst: d0, N: N0}, {BQ: bQ1, Scales: bS1, Dst: d1, N: N1}})
			if i := firstBitDiff(d0, want0); i >= 0 {
				t.Errorf("N=(%d,%d) workers=%d: op0 dst[%d] = %v, per-op call %v", N0, N1, workers, i, d0[i], want0[i])
			}
			if i := firstBitDiff(d1, want1); i >= 0 {
				t.Errorf("N=(%d,%d) workers=%d: op1 dst[%d] = %v, per-op call %v", N0, N1, workers, i, d1[i], want1[i])
			}
		}
	}
}

// TestW8A8GroupedBatch_exportedMatchesMatmulBTInto: the same through the exported surface, MatmulBTBatchInto over W8A8
// WeightMats against WeightMat.MatmulBTInto per op ("each op's output is the bits MatmulBTInto gives it").
func TestW8A8GroupedBatch_exportedMatchesMatmulBTInto(t *testing.T) {
	const M, K, N0, N1 = 1, 896, 151, 896
	a, bQ0, bS0 := w8a8PairData(M, K, N0, 21)
	_, bQ1, bS1 := w8a8PairData(M, K, N1, 22)
	w0 := WrapInt8(bQ0, bS0, N0, K, true)
	w1 := WrapInt8(bQ1, bS1, N1, K, true)
	var ws Workspace
	ws.SetActQuantGroup(32)
	ws.SetThreshold(0)
	ws.SetWorkers(4)
	want1 := make([]float32, M*N1)
	w1.MatmulBTInto(&ws, a, want1, M)
	d0 := make([]float32, M*N0)
	d1 := make([]float32, M*N1)
	MatmulBTBatchInto(&ws, a, M, []BatchOp{{W: &w0, Dst: d0}, {W: &w1, Dst: d1}})
	if i := firstBitDiff(d1, want1); i >= 0 {
		t.Errorf("MatmulBTBatchInto op1 (N=%d after an N=%d op): dst[%d] = %v, MatmulBTInto %v", N1, N0, i, d1[i], want1[i])
	}
}

// TestW8A8GroupedSpan_anySplitMatchesWhole: w8a8GroupedSpan over any [n0, n1) writes exactly the bits the whole [0, N)
// call writes for those columns, at every split parity and for odd and even N, including a span of one odd column.
func TestW8A8GroupedSpan_anySplitMatchesWhole(t *testing.T) {
	const K = 256
	for _, M := range []int{1, 5} {
		for _, N := range []int{1, 2, 7, 8, 13} {
			a, bQ, bS := w8a8PairData(M, K, N, uint64(100+N))
			var ws Workspace
			aq, aS, nG := quantizeActGrouped(&ws, 32, a, M, K)
			if act32TileRows(M, K) > 0 {
				act32Interleave(&ws, aq, aS, M, K, nG)
			}
			whole := make([]float32, M*N)
			w8a8GroupedSpan(aq, aS, bQ, bS, whole, M, K, N, nG, 0, N)
			for n0 := range N {
				for n1 := n0 + 1; n1 <= N; n1++ {
					got := make([]float32, M*N)
					w8a8GroupedSpan(aq, aS, bQ, bS, got, M, K, N, nG, n0, n1)
					for m := range M {
						for n := n0; n < n1; n++ {
							if i := m*N + n; math.Float32bits(got[i]) != math.Float32bits(whole[i]) {
								t.Fatalf("M=%d N=%d span [%d,%d): dst[%d,%d] = %v, whole-span call %v", M, N, n0, n1, m, n, got[i], whole[i])
							}
						}
					}
				}
			}
		}
	}
}
