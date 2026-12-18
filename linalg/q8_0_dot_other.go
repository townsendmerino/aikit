//go:build !arm64 && !amd64

package linalg

func q8_0Native() bool { return false }

func dotQ8_0(row []byte, aq []int8, aS []float32, K int) float32 {
	return dotQ8_0Go(row, aq, aS, K)
}

func q8_0DotSpan(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1 int) {
	rb := Q8_0RowBytes(K)
	for n := n0; n < n1; n++ {
		row := raw[n*rb : (n+1)*rb]
		for m := range M {
			g := m * nG
			dst[m*N+n] = dotQ8_0(row, aq[m*K:m*K+K], aS[g:g+nG], K)
		}
	}
}

// q8_0PrepScales does nothing here: q8_0DotSpan takes the activation scales as quantized.
func q8_0PrepScales(*Workspace, []float32, int, int) {}
