//go:build amd64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// dotQ8_0AVX2 is dotQ8_0Go's bits for nG Q8_0 blocks (34 bytes each) against 32·nG codes in [-127, 127] and nG scales.
// It needs AVX2 and F16C.
//
//go:noescape
func dotQ8_0AVX2(row *byte, aq *int8, aS *float32, nG int) float32

// q8_0Tile4AVX2 runs one Q8_0 weight row against four activation rows (aq, K bytes apart), writing four results to
// out[0..3], each dotQ8_0Go's bits. aS4 holds the four rows' scales as q8_0PrepScales leaves them.
//
//go:noescape
func q8_0Tile4AVX2(row *byte, aq *int8, K int, aS4 *float32, nG int, out *float32)

// q8_0Cols4AVX2 runs one activation row against four Q8_0 weight rows, rb bytes apart, writing four results to out[0..3],
// each dotQ8_0Go's bits.
//
//go:noescape
func q8_0Cols4AVX2(rows *byte, rb int, aq *int8, aS *float32, nG int, out *float32)

func q8_0Native() bool { return cpufeat.HasQ4KAVX2 }

func dotQ8_0(row []byte, aq []int8, aS []float32, K int) float32 {
	nG := K / q8_0BlockElems
	if !cpufeat.HasQ4KAVX2 || nG == 0 {
		return dotQ8_0Go(row, aq, aS, K)
	}
	return dotQ8_0AVX2(&row[0], &aq[0], &aS[0], nG)
}

// q8_0TileRows is how many leading rows of an M-row product the tile takes: a multiple of 4, or 0.
func q8_0TileRows(M int) int {
	if !cpufeat.HasQ4KAVX2 {
		return 0
	}
	return M &^ 3
}

// q8_0PrepScales puts the scales of the rows the tile takes in its order, in place: each four rows of nG scales become nG
// groups of four. q8_0DotSpan expects it done once, before the fan-out.
func q8_0PrepScales(ws *Workspace, aS []float32, M, nG int) {
	mt := q8_0TileRows(M)
	if mt == 0 {
		return
	}
	tmp := ws.deqBuf(4 * nG)
	for m := 0; m < mt; m += 4 {
		s := aS[m*nG : (m+4)*nG]
		for g := range nG {
			for r := range 4 {
				tmp[4*g+r] = s[r*nG+g]
			}
		}
		copy(s, tmp)
	}
}

// q8_0DotSpan computes columns [n0, n1) of an M×N Q8_0 product: the rows the tile takes in L2-sized panels, the rest
// four weight rows at a time.
func q8_0DotSpan(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1 int) {
	rb := Q8_0RowBytes(K)
	mt, panel := q8_0TileRows(M), kqPanelRows(K)
	var out [4]float32
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n++ {
			w := &raw[n*rb]
			for m := m0; m < m1; m += 4 {
				q8_0Tile4AVX2(w, &aq[m*K], K, &aS[m*nG], nG, &out[0])
				dst[m*N+n], dst[(m+1)*N+n], dst[(m+2)*N+n], dst[(m+3)*N+n] = out[0], out[1], out[2], out[3]
			}
		}
	}
	for m := mt; m < M; m++ {
		aqm, aSm, d, n := aq[m*K:m*K+K], aS[m*nG:m*nG+nG], dst[m*N:m*N+N], n0
		if cpufeat.HasQ4KAVX2 && nG > 0 {
			for ; n+4 <= n1; n += 4 {
				q8_0Cols4AVX2(&raw[n*rb], rb, &aqm[0], &aSm[0], nG, &d[n])
			}
		}
		for ; n < n1; n++ {
			d[n] = dotQ8_0(raw[n*rb:(n+1)*rb], aqm, aSm, K)
		}
	}
}
