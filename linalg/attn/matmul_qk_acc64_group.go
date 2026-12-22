package attn

import "github.com/townsendmerino/aikit/v2/linalg/internal/shape"

// MatmulQKAcc64Group computes dst[G,N] = a[G,K] · bMat[N,K]ᵀ, f64-accumulated — G query heads
// that share ONE kv head's K data (bOff/rowStride select the shared kv head, same convention as
// MatmulQKAcc64), each with its own query row in a. This is decode's GQA shape.
//
// BIT-IDENTICAL to calling MatmulQKAcc64 once per head: every (head, key) score is the same
// d-ascending f64 fold, whatever other scores are computed in between.
// TestMatmulQKAcc64Group_matchesUngrouped is the check.
//
// G=6 and G=7 have their own kernels (amd64, arm64). Every other G is the G-row MatmulQKAcc64 call,
// which on amd64 takes the heads in fours and a last two (attn_acc64_rows_amd64.go) and elsewhere one
// at a time. Sharing a key's load alone does not pay: a Go loop that folds the heads together is
// several times slower than separate vector calls.
//
// Output contract: overwrites dst; do not pre-zero. Every score in the M×N (or G-row group) block it covers is written, one dot each.
func MatmulQKAcc64Group(a, bMat, dst []float32, G, K, N, bOff, rowStride int) {
	checkMatmulQKAcc64Group(len(a), len(bMat), len(dst), G, K, N, bOff, rowStride)
	j0 := qkAcc64GroupKeys(a, bMat, dst, G, K, N, bOff, rowStride)
	if j0 == 0 {
		MatmulQKAcc64(a, bMat, dst, G, K, N, bOff, rowStride)
		return
	}
	if j0 >= N {
		return
	}
	for g := range G {
		MatmulQKAcc64(a[g*K:(g+1)*K], bMat, dst[g*N+j0:g*N+N], 1, K, N-j0, bOff+j0*rowStride, rowStride)
	}
}

func checkMatmulQKAcc64Group(aLen, bLen, dstLen, G, K, N, bOff, rowStride int) {
	if G < 0 || K < 0 || N < 0 || bOff < 0 || rowStride < K {
		panic("linalg: MatmulQKAcc64Group invalid shape")
	}
	shape.RequireExactLen("MatmulQKAcc64Group", "a", aLen, shape.Mul(G, K))
	shape.RequireExactLen("MatmulQKAcc64Group", "dst", dstLen, shape.Mul(G, N))
	need := shape.Add(shape.Add(bOff, shape.Mul(max(0, N-1), rowStride)), K)
	if need < 0 || bLen < need { // need < 0: the span overflows int
		panic("linalg: MatmulQKAcc64Group bMat too short for the given shape/strides")
	}
}
