//go:build arm64

package linalg

import (
	"unsafe"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// The batched (M > 1) path of the matmuls that take per-32 activation scales: four activation rows against two weight rows a call.
// Each output keeps the one-row dot's f32 operations in its group order, one lane per activation row, so a row's bits do not depend
// on M.

//go:noescape
func q4kRowConstsNEON(row *byte, out *float32, nSB int)

//go:noescape
func q5kRowConstsNEON(row *byte, out *float32, nSB int)

//go:noescape
func q4kTile4x2SDOT(w0, w1 *byte, aq *int8, aS, sumf, c0, c1, acc *float32, nSB int)

//go:noescape
func q5kTile4x2SDOT(w0, w1 *byte, aq *int8, aS, sumf, c0, c1, acc *float32, nSB int)

//go:noescape
func q6kTile4x2SDOT(w0, w1 *byte, aq *int8, aS, acc *float32, nSB int)

//go:noescape
func i8Tile4x2SDOT(w0, w1, aq *int8, aS, acc *float32, nG int)

//go:noescape
func interleave4RowsNEON(dst, src *int8, stride, n16 int)

const (
	// tilePanelBytes is how much activation one panel of rows spans: half of a performance core's 128 KiB L1d, so a panel stays
	// resident while the weight rows stream past it.
	tilePanelBytes = 64 << 10
	// tilePanelRows caps a panel, and so the running sums a span keeps on its stack.
	tilePanelRows = 32
)

// act32TileRows is how many of M activation rows the tiles take; the first that many are interleaved by act32Interleave and the
// rest keep their own layout for the one-row dots.
func act32TileRows(M, K int) int {
	if !cpufeat.HasDotProd {
		return 0
	}
	if K == 0 {
		return 0
	}
	return M &^ 3
}

// act32Panel is the rows per panel, a multiple of 4, for rows of K bytes (K may be zero: a span asks before it finds no tile rows).
func act32Panel(K int) int { return min(max(tilePanelBytes/max(K, 1)&^3, 4), tilePanelRows) }

// act32Interleave rewrites the first act32TileRows(M, K) rows of aq (K a multiple of 32) and aS (nG a row) in place, four rows at a
// time: aq by four bytes, aS by one value. It uses ws's dequant scratch.
func act32Interleave(ws *Workspace, aq []int8, aS []float32, M, K, nG int) {
	tmp := ws.deqBuf(K) // 4·K bytes; nG is K/32, so aS's 4·nG values fit too
	tmp8 := unsafe.Slice((*int8)(unsafe.Pointer(&tmp[0])), 4*K)
	for m := 0; m < act32TileRows(M, K); m += 4 {
		q := aq[m*K : (m+4)*K]
		interleave4RowsNEON(&tmp8[0], &q[0], K, K/16)
		copy(q, tmp8)
		s := aS[m*nG : (m+4)*nG]
		for g := range nG {
			for j := range 4 {
				tmp[4*g+j] = s[j*nG+g]
			}
		}
		copy(s, tmp)
	}
}

// q4kTileSums writes float32(sums) of the first act32TileRows(M, K) rows to sumf, interleaved as act32Interleave leaves aS.
func q4kTileSums(sums []int32, sumf []float32, M, K, nG int) {
	for m := 0; m < act32TileRows(M, K); m += 4 {
		s, d := sums[m*nG:(m+4)*nG], sumf[m*nG:(m+4)*nG]
		for g := range nG {
			for j := range 4 {
				d[4*g+j] = float32(s[j*nG+g])
			}
		}
	}
}

// q4kTileSpan computes output columns [n0, n1) of matmulQ4K for the interleaved rows, the first act32TileRows(M, K).
func q4kTileSpan(raw []byte, aq []int8, aS, sumf, dst []float32, M, K, N, nG, n0, n1 int) {
	var (
		c   [2][16 * q4kDotChunk]float32
		acc [tilePanelRows / 4][8]float32
	)
	mt, rb, nSB, panel := act32TileRows(M, K), Q4KRowBytes(K), K/qkK, act32Panel(K)
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n += 2 {
			n2 := min(n+1, n1-1) // an odd last column runs beside itself
			w0, w1 := raw[n*rb:(n+1)*rb], raw[n2*rb:(n2+1)*rb]
			clear(acc[:])
			for b := 0; b < nSB; b += q4kDotChunk {
				nb := min(q4kDotChunk, nSB-b)
				q4kRowConstsNEON(&w0[b*q4kBlockB], &c[0][0], nb)
				q4kRowConstsNEON(&w1[b*q4kBlockB], &c[1][0], nb)
				for m := m0; m < m1; m += 4 {
					s := m*nG + 4*8*b
					q4kTile4x2SDOT(&w0[b*q4kBlockB], &w1[b*q4kBlockB], &aq[m*K+4*qkK*b], &aS[s], &sumf[s],
						&c[0][0], &c[1][0], &acc[(m-m0)/4][0], nb)
				}
			}
			for m := m0; m < m1; m++ {
				a := &acc[(m-m0)/4]
				dst[m*N+n], dst[m*N+n2] = a[m&3], a[4+m&3]
			}
		}
	}
}

// q5kTileSpan computes output columns [n0, n1) of matmulQ5K for the interleaved rows, the first act32TileRows(M, K).
func q5kTileSpan(raw []byte, aq []int8, aS, sumf, dst []float32, M, K, N, nG, n0, n1 int) {
	var (
		c   [2][16 * q4kDotChunk]float32
		acc [tilePanelRows / 4][8]float32
	)
	mt, rb, nSB, panel := act32TileRows(M, K), Q5KRowBytes(K), K/qkK, act32Panel(K)
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n += 2 {
			n2 := min(n+1, n1-1)
			w0, w1 := raw[n*rb:(n+1)*rb], raw[n2*rb:(n2+1)*rb]
			clear(acc[:])
			for b := 0; b < nSB; b += q4kDotChunk {
				nb := min(q4kDotChunk, nSB-b)
				q5kRowConstsNEON(&w0[b*q5kBlockB], &c[0][0], nb)
				q5kRowConstsNEON(&w1[b*q5kBlockB], &c[1][0], nb)
				for m := m0; m < m1; m += 4 {
					s := m*nG + 4*8*b
					q5kTile4x2SDOT(&w0[b*q5kBlockB], &w1[b*q5kBlockB], &aq[m*K+4*qkK*b], &aS[s], &sumf[s],
						&c[0][0], &c[1][0], &acc[(m-m0)/4][0], nb)
				}
			}
			for m := m0; m < m1; m++ {
				a := &acc[(m-m0)/4]
				dst[m*N+n], dst[m*N+n2] = a[m&3], a[4+m&3]
			}
		}
	}
}

// q6kTileSpan computes output columns [n0, n1) of matmulQ6K for the interleaved rows, the first act32TileRows(M, K).
func q6kTileSpan(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1 int) {
	var acc [tilePanelRows / 4][8]float32
	mt, rb, nSB, panel := act32TileRows(M, K), Q6KRowBytes(K), K/qkK, act32Panel(K)
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n += 2 {
			n2 := min(n+1, n1-1)
			w0, w1 := raw[n*rb:(n+1)*rb], raw[n2*rb:(n2+1)*rb]
			clear(acc[:])
			for m := m0; m < m1; m += 4 {
				q6kTile4x2SDOT(&w0[0], &w1[0], &aq[m*K], &aS[m*nG], &acc[(m-m0)/4][0], nSB)
			}
			for m := m0; m < m1; m++ {
				a := &acc[(m-m0)/4]
				dst[m*N+n], dst[m*N+n2] = a[m&3], a[4+m&3]
			}
		}
	}
}

// w8a8GroupedSpan computes output columns [n0, n1) across M rows with per-32 activation scales, on activations act32Interleave has
// been over.
func w8a8GroupedSpan(aq []int8, aS []float32, bQ []int8, bScales, dst []float32, M, K, N, nG, n0, n1 int) {
	mt, panel := act32TileRows(M, K), act32Panel(K)
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n += 2 {
			n2 := min(n+1, n1-1) // an odd last column runs beside itself
			for m := m0; m < m1; m += 4 {
				var acc [8]float32
				i8Tile4x2SDOT(&bQ[n*K], &bQ[n2*K], &aq[m*K], &aS[m*nG], &acc[0], nG)
				for j := range 4 {
					dst[(m+j)*N+n], dst[(m+j)*N+n2] = acc[j]*bScales[n], acc[4+j]*bScales[n2]
				}
			}
		}
	}
	for n := n0; n < n1 && mt < M; n++ {
		w := bQ[n*K : n*K+K]
		for m := mt; m < M; m++ {
			dst[m*N+n] = dotI8Scaled32(aq[m*K:m*K+K], w, aS[m*nG:m*nG+nG]) * bScales[n]
		}
	}
}
