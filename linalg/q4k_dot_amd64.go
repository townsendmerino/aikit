//go:build amd64

package linalg

import "github.com/townsendmerino/aikit/internal/cpufeat"

//go:noescape
func dotQ4KAVX2(row *byte, aq *int8, aS *float32, asumf *float32, nSB int) float32

// dotQ4K is the per-row Q4_K dot (q4k.go): the AVX2 kernel when available, the Go oracle otherwise.
// asumf[g] = aS[g]·sums[g], precomputed once per activation row by matmulQ4K.
func dotQ4K(row []byte, aq []int8, aS []float32, sums []int32, asumf []float32, K int) float32 {
	if cpufeat.HasQ4KAVX2 && K >= qkK {
		return dotQ4KAVX2(&row[0], &aq[0], &aS[0], &asumf[0], K/qkK)
	}
	return dotQ4KGo(row, aq, aS, sums, K)
}

//go:noescape
func dotQ4KTile4RowAVX2(row *byte, aq *int8, aqStride int, aS *float32, asumf *float32, sStride int, dst *float32, nSB int)

// q4kTileRows computes column n of matmulQ4K for the first M&^3 activation rows, four at a time through
// dotQ4KTile4RowAVX2, which decodes the weight row's super-blocks once per four rows and gives each output
// dotQ4KAVX2's bits. It returns the rows it took; the rest are the caller's. aS and asumf hold nG entries
// per row; dst is row-major with N columns.
func q4kTileRows(row []byte, aq []int8, aS, asumf, dst []float32, M, N, K, nG, n int) int {
	if !cpufeat.HasQ4KAVX2 || K < qkK || M < 4 {
		return 0
	}
	mFull := M &^ 3
	var out [4]float32
	for m := 0; m < mFull; m += 4 {
		dotQ4KTile4RowAVX2(&row[0], &aq[m*K], K, &aS[m*nG], &asumf[m*nG], nG*4, &out[0], K/qkK)
		dst[m*N+n], dst[(m+1)*N+n], dst[(m+2)*N+n], dst[(m+3)*N+n] = out[0], out[1], out[2], out[3]
	}
	return mFull
}
