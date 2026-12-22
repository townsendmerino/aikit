//go:build arm64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// dotQ8_0SDOT is in q8_0_arm64.s: nG Q8_0 blocks (34 bytes each: f16 d, then 32 int8 qs)
// against 32·nG int8 activations and nG per-group f32 scales. Accumulates into 8 lanes
// without FMA and reduces in dotQ8_0Go's tree, so the result is bit-identical to dotQ8_0Go.
// DotProd cores only.
//
//go:noescape
func dotQ8_0SDOT(row *byte, aq *int8, aS *float32, nG int) float32

// q8_0Tile4x1SDOT is in q8_0_arm64.s: one Q8_0 weight row against four activation rows
// (aq[0..3], aqStride bytes apart; aS[0..3], aSStride float32s apart), writing four results
// to out[0..3], each bit-identical to dotQ8_0Go. DotProd cores only.
//
//go:noescape
func q8_0Tile4x1SDOT(row *byte, aq *int8, aqStride int, aS *float32, aSStride int, nG int, out *float32)

func q8_0Native() bool { return cpufeat.HasDotProd }

func dotQ8_0(row []byte, aq []int8, aS []float32, K int) float32 {
	nG := K / q8_0BlockElems
	if !cpufeat.HasDotProd || nG == 0 {
		return dotQ8_0Go(row, aq, aS, K)
	}
	return dotQ8_0SDOT(&row[0], &aq[0], &aS[0], nG)
}

// q8_0DotSpan computes columns [n0, n1) of an M×N Q8_0 product: the rows the tile takes in panels of w8a8PanelBytes of
// activation, the rest through dotQ8_0.
func q8_0DotSpan(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1 int) {
	q8_0DotSpanPanel(raw, aq, aS, dst, M, K, N, nG, n0, n1, w8a8PanelBytes)
}

// q8_0DotSpanPanel is q8_0DotSpan with the panel size a parameter, which changes no output.
func q8_0DotSpanPanel(raw []byte, aq []int8, aS, dst []float32, M, K, N, nG, n0, n1, panelBytes int) {
	rb := Q8_0RowBytes(K)
	mt := 0 // the rows the tile takes
	if cpufeat.HasDotProd && nG > 0 {
		mt = M &^ 3
	}
	panel := tilePanelRowsFor(panelBytes, K+4*nG)
	var out4 [4]float32
	for m0 := 0; m0 < mt; m0 += panel {
		m1 := min(m0+panel, mt)
		for n := n0; n < n1; n++ {
			w := &raw[n*rb]
			for m := m0; m < m1; m += 4 {
				q8_0Tile4x1SDOT(w, &aq[m*K], K, &aS[m*nG], nG, nG, &out4[0])
				dst[m*N+n], dst[(m+1)*N+n], dst[(m+2)*N+n], dst[(m+3)*N+n] = out4[0], out4[1], out4[2], out4[3]
			}
		}
	}
	for n := n0; n < n1 && mt < M; n++ {
		row := raw[n*rb : (n+1)*rb]
		for m := mt; m < M; m++ {
			g := m * nG
			dst[m*N+n] = dotQ8_0(row, aq[m*K:m*K+K], aS[g:g+nG], K)
		}
	}
}

// q8_0PrepScales does nothing here: q8_0DotSpan takes the activation scales as quantized.
func q8_0PrepScales(*Workspace, []float32, int, int) {}
