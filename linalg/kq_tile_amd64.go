//go:build amd64

package linalg

import (
	"unsafe"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

//go:noescape
func q4kTile4AVX2(w *byte, aq *int8, aS *float32, asumf *float32, rowStride int, nSB int, dst *float32, dstStride int)

//go:noescape
func q5kTile4AVX2(w *byte, aq *int8, aS *float32, asumf *float32, rowStride int, nSB int, dst *float32, dstStride int)

//go:noescape
func q6kTile4AVX2(w *byte, aq *int8, aS *float32, rowStride int, nSB int, dst *float32, dstStride int)

// kqTileOff turns the amd64 K-quant prompt tile off, for tests and benchmarks that compare it with the one-row dots.
var kqTileOff bool

// kqPanelBytes is the activation bytes (codes, scales and asumf) a worker keeps in L2 while its weight rows pass.
var kqPanelBytes = 128 << 10

// kqTileRows is how many leading rows of an M×K product the amd64 K-quant tile takes: a multiple of 4, or 0.
// It answers for matmulQ4K, matmulQ5K and matmulQ6K only; act32TileRows (arm64's int8 tile) stays 0 here.
func kqTileRows(M, K int) int {
	if kqTileOff || !cpufeat.HasQ4KAVX2 || K < qkK || K%qkK != 0 {
		return 0
	}
	return M &^ 3
}

// kqPanelRows is the prompt rows a panel holds: a multiple of 4, at least 4.
func kqPanelRows(K int) int { return max(min(kqPanelBytes/(K+K/4), 1<<30)&^3, 4) }

// kqInterleave4 rewrites the first mt rows of aq (mt a multiple of 4, K a multiple of 32) in place, four rows at a time,
// into q4kTile4AVX2's order: group G's 128 bytes are vectors j = 0..3 of [rows 0-3, bytes 4j..4j+3 | rows 0-3, bytes
// 16+4j..16+4j+3]. It uses ws's dequant scratch (4·K bytes).
func kqInterleave4(ws *Workspace, aq []int8, K, mt int) {
	tmp := ws.deqBuf(K)
	t := unsafe.Slice((*uint32)(unsafe.Pointer(&tmp[0])), K)
	for m := 0; m < mt; m += 4 {
		q := aq[m*K : (m+4)*K]
		src := unsafe.Slice((*uint32)(unsafe.Pointer(&q[0])), K) // 4 rows of K/4 words
		kw := K / 4
		for G := range K / 32 {
			for j := range 4 {
				o := G*32 + j*8
				for r := range 4 {
					s := r*kw + G*8 + j
					t[o+r] = src[s]
					t[o+4+r] = src[s+4]
				}
			}
		}
		copy(src, t)
	}
}

// matmulQ4KTiled is matmulQ4K's prompt path on amd64: the first mt rows (interleaved here) through q4kTile4AVX2 in
// L2 panels, the rest through dotQ4K. Every output is dotQ4K's bits.
func matmulQ4KTiled(ws *Workspace, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	kqTiled(ws, kqQ4, aq, aS, sums, asumf, raw, dst, M, K, N, nG, mt)
}

// matmulQ5KTiled is matmulQ4KTiled for Q5_K: q5kTile4AVX2 and dotQ5K.
func matmulQ5KTiled(ws *Workspace, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	kqTiled(ws, kqQ5, aq, aS, sums, asumf, raw, dst, M, K, N, nG, mt)
}

// matmulQ6KTiled is matmulQ4KTiled for Q6_K: q6kTile4AVX2 and dotQ6K, with no group sums or minimums.
func matmulQ6KTiled(ws *Workspace, aq []int8, aS []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	kqTiled(ws, kqQ6, aq, aS, nil, nil, raw, dst, M, K, N, nG, mt)
}

// The K-quant kinds kqTiled runs.
const (
	kqQ4 = iota
	kqQ5
	kqQ6
)

// kqTiled runs a Q4_K, Q5_K or Q6_K product's columns over the workspace: the first mt rows through the kind's tile in
// panels of kqPanelRows, the rest through its one-row dot. sums and asumf are nil for Q6_K.
func kqTiled(ws *Workspace, kind int, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt int) {
	kqInterleave4(ws, aq, K, mt)
	kqKind := [...]uint8{kqQ4: kqQ4K, kqQ5: kqQ5K, kqQ6: kqQ6K}[kind]
	if M*N*K < ws.thr() || N < 2 {
		kqTiledSpan(kqKind, aq, aS, sums, asumf, raw, dst, M, K, N, nG, mt, 0, N)
		return
	}
	ws.parallel(N, func(n0, n1 int) {
		kqTiledSpan(kqKind, aq, aS, sums, asumf, raw, dst, M, K, N, nG, mt, n0, n1)
	})
}

func kqTiledSpan(kqKind uint8, aq []int8, aS []float32, sums []int32, asumf []float32, raw []byte, dst []float32, M, K, N, nG, mt, n0, n1 int) {
	var rb int
	switch kqKind {
	case kqQ4K:
		rb = Q4KRowBytes(K)
	case kqQ5K:
		rb = Q5KRowBytes(K)
	default:
		rb = Q6KRowBytes(K)
	}
	nSB, panel := K/qkK, kqPanelRows(K)
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n++ {
			w := &raw[n*rb]
			for m := m0; m < m1; m += 4 {
				switch kqKind {
				case kqQ4K:
					q4kTile4AVX2(w, &aq[m*K], &aS[m*nG], &asumf[m*nG], nG*4, nSB, &dst[m*N+n], N*4)
				case kqQ5K:
					q5kTile4AVX2(w, &aq[m*K], &aS[m*nG], &asumf[m*nG], nG*4, nSB, &dst[m*N+n], N*4)
				default:
					q6kTile4AVX2(w, &aq[m*K], &aS[m*nG], nG*4, nSB, &dst[m*N+n], N*4)
				}
			}
		}
	}
	for n := n0; n < n1 && mt < M; n++ {
		row := raw[n*rb : (n+1)*rb]
		for m := mt; m < M; m++ {
			g := m * nG
			switch kqKind {
			case kqQ4K:
				dst[m*N+n] = dotQ4K(row, aq[m*K:m*K+K], aS[g:g+nG], sums[g:g+nG], asumf[g:g+nG], K)
			case kqQ5K:
				dst[m*N+n] = dotQ5K(row, aq[m*K:m*K+K], aS[g:g+nG], sums[g:g+nG], asumf[g:g+nG], K)
			default:
				dst[m*N+n] = dotQ6K(row, aq[m*K:m*K+K], aS[g:g+nG], K)
			}
		}
	}
}
