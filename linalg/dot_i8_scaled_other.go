//go:build !amd64

package linalg

// w8a8GroupedSpan computes output columns [n0, n1) across M rows with per-32 activation scales.
func w8a8GroupedSpan(aq []int8, aS []float32, bQ []int8, bScales, dst []float32, M, K, N, nG, n0, n1 int) {
	for n := n0; n < n1; n++ {
		w := bQ[n*K : n*K+K]
		for m := range M {
			dst[m*N+n] = dotI8Scaled32(aq[m*K:m*K+K], w, aS[m*nG:m*nG+nG]) * bScales[n]
		}
	}
}
