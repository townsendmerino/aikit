//go:build amd64

package attn

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// AVX2 kernels that take four or two query rows against one KV head at a time (attn_acc64_rows_amd64.s has the bit-identity
// argument). qkAcc64Rows and avAcc64Rows drive them for every multi-row acc64 call: a batched prefill's rows, and a decode step's
// heads that share one KV head. A kernel needs at least one key, one block and one group of four dims, and
// cpufeat.HasAVX2 (the F16 forms cpufeat.HasF16C too).

// qkAcc64Rows4AVX8 writes four rows' scores over nBlocks x 8 keys of K = 4*k4 dims. q holds the rows widened to f64, qStrideBytes
// apart; rows and dst strides are in bytes.
//
//go:noescape
func qkAcc64Rows4AVX8(q *float64, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

// qkAcc64Rows4AVX8F16 is qkAcc64Rows4AVX8 over a binary16 key cache.
//
//go:noescape
func qkAcc64Rows4AVX8F16(q *float64, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

// qkAcc64Rows2AVX16 writes two rows' scores over nBlocks x 16 keys; the arguments are qkAcc64Rows4AVX8's.
//
//go:noescape
func qkAcc64Rows2AVX16(q *float64, qStrideBytes int, rows *float32, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

// qkAcc64Rows2AVX16F16 is qkAcc64Rows2AVX16 over a binary16 key cache.
//
//go:noescape
func qkAcc64Rows2AVX16F16(q *float64, qStrideBytes int, rows *uint16, rowStrideBytes int, k4 int, nBlocks int, dst *float32, dstStrideBytes int)

// avAcc64Rows4AVX8 adds nKeys keys of an 8-dim block of values, weighted by four rows' scores, to the four rows' f64 sums at acc.
// w holds the scores widened to f64, wStrideBytes apart. The sums carry over from call to call, so the caller zeroes them first.
//
//go:noescape
func avAcc64Rows4AVX8(w *float64, wStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)

// avAcc64Rows4AVX8F16 is avAcc64Rows4AVX8 over a binary16 value cache.
//
//go:noescape
func avAcc64Rows4AVX8F16(w *float64, wStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)

// avAcc64Rows2AVX16 is avAcc64Rows4AVX8 for two rows and a 16-dim block.
//
//go:noescape
func avAcc64Rows2AVX16(w *float64, wStrideBytes int, vals *float32, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)

// avAcc64Rows2AVX16F16 is avAcc64Rows2AVX16 over a binary16 value cache.
//
//go:noescape
func avAcc64Rows2AVX16F16(w *float64, wStrideBytes int, vals *uint16, nKeys int, rowStrideBytes int, acc *float64, accStrideBytes int)

// widenF64AVX2 widens 4*n4 values, n4 >= 1.
//
//go:noescape
func widenF64AVX2(dst *float64, src *float32, n4 int)

const (
	rowsKeyChunk  = 64  // keys taken before moving to the next rows, so their K or V stays in L1 (a multiple of 16)
	rowsQKMaxDims = 256 // widest head the QK path widens on the stack; wider heads run row by row
	rowsAVBatch   = 8   // rows whose value sums are live at once (a multiple of 4)
	rowsAVStrip   = 64  // dims whose value sums are live at once (a multiple of 16)
)

func rowsKernelsOK[T kvElem]() bool {
	var z T
	_, isHalf := any(z).(uint16)
	return cpufeat.HasAVX2 && (!isHalf || cpufeat.HasF16C)
}

// widenF64 writes src widened to dst.
func widenF64(dst []float64, src []float32) {
	n := len(src) &^ 3
	if n > 0 {
		_ = dst[n-1]
		widenF64AVX2(&dst[0], &src[0], n/4)
	}
	for i := n; i < len(src); i++ {
		dst[i] = float64(src[i])
	}
}

// qkAcc64Rows scores the rows of an M-row QKᵀ that the four- and two-row kernels take. It returns the rows it covered (0, or M
// less an odd last row) and the keys it wrote for each; the caller finishes the remaining keys and rows one row at a time.
func qkAcc64Rows[T kvElem](a []float32, bMat []T, dst []float32, M, K, N, bOff, rowStride int) (rows, keys int) {
	rows, keys = M&^1, N&^7
	if M&2 != 0 {
		keys = N &^ 15
	}
	if rows == 0 || keys == 0 || K == 0 || K%4 != 0 || K > rowsQKMaxDims || !rowsKernelsOK[T]() {
		return 0, 0
	}
	if K <= rowsQKMaxDims/2 { // the common widths clear half the scratch
		var q [4 * rowsQKMaxDims / 2]float64
		qkAcc64RowsIn(q[:], a, bMat, dst, rows, keys, K, N, bOff, rowStride)
	} else {
		var q [4 * rowsQKMaxDims]float64
		qkAcc64RowsIn(q[:], a, bMat, dst, rows, keys, K, N, bOff, rowStride)
	}
	return rows, keys
}

func qkAcc64RowsIn[T kvElem](q []float64, a []float32, bMat []T, dst []float32, rows, keys, K, N, bOff, rowStride int) {
	for j := 0; j < keys; j += rowsKeyChunk {
		n := min(rowsKeyChunk, keys-j)
		b := &bMat[bOff+j*rowStride]
		for i := 0; i < rows; {
			g := 4
			if rows-i < 4 {
				g = 2
			}
			widenF64(q, a[i*K:(i+g)*K])
			switch b := any(b).(type) {
			case *float32:
				if g == 4 {
					qkAcc64Rows4AVX8(&q[0], K*8, b, rowStride*4, K/4, n/8, &dst[i*N+j], N*4)
				} else {
					qkAcc64Rows2AVX16(&q[0], K*8, b, rowStride*4, K/4, n/16, &dst[i*N+j], N*4)
				}
			case *uint16:
				if g == 4 {
					qkAcc64Rows4AVX8F16(&q[0], K*8, b, rowStride*2, K/4, n/8, &dst[i*N+j], N*4)
				} else {
					qkAcc64Rows2AVX16F16(&q[0], K*8, b, rowStride*2, K/4, n/16, &dst[i*N+j], N*4)
				}
			}
			i += g
		}
	}
}

// avAcc64Rows computes the rows of an M-row scores·V that the four- and two-row kernels take. It returns the rows it covered (0, or
// M less an odd last row) and the output dims it wrote for each; the caller finishes the remaining dims and rows one row at a time.
func avAcc64Rows[T kvElem](scores []float32, vals []T, dst []float32, M, nKeys, hd, headOff, rowStride int) (rows, dims int) {
	rows, dims = M&^1, hd&^7
	if M&2 != 0 {
		dims = hd &^ 15
	}
	if rows == 0 || dims == 0 || nKeys == 0 || !rowsKernelsOK[T]() {
		return 0, 0
	}
	var w [rowsAVBatch * rowsKeyChunk]float64
	var acc [rowsAVBatch * rowsAVStrip]float64
	for i := 0; i < rows; i += rowsAVBatch {
		m := min(rowsAVBatch, rows-i)
		for d := 0; d < dims; d += rowsAVStrip {
			width := min(rowsAVStrip, dims-d)
			clear(acc[:m*rowsAVStrip])
			for s := 0; s < nKeys; s += rowsKeyChunk {
				n := min(rowsKeyChunk, nKeys-s)
				for r := range m {
					widenF64(w[r*rowsKeyChunk:], scores[(i+r)*nKeys+s:(i+r)*nKeys+s+n])
				}
				avAcc64RowsBlock(&w, &acc, vals[headOff+s*rowStride+d:], m, n, width, rowStride)
			}
			for r := range m {
				sums := acc[r*rowsAVStrip : r*rowsAVStrip+width]
				out := dst[(i+r)*hd+d : (i+r)*hd+d+width]
				for e, v := range sums {
					out[e] = float32(v)
				}
			}
		}
	}
	return rows, dims
}

// avAcc64RowsBlock adds n keys of a width-dim strip of values to m rows' sums: fours of rows, then the last two.
func avAcc64RowsBlock[T kvElem](w *[rowsAVBatch * rowsKeyChunk]float64, acc *[rowsAVBatch * rowsAVStrip]float64, vals []T, m, n, width, rowStride int) {
	const ws, as = rowsKeyChunk * 8, rowsAVStrip * 8
	for r := 0; r < m; r += 4 {
		four := m-r >= 4
		step := 8
		if !four {
			step = 16
		}
		for e := 0; e < width; e += step {
			wp, ap := &w[r*rowsKeyChunk], &acc[r*rowsAVStrip+e]
			switch v := any(&vals[e]).(type) {
			case *float32:
				if four {
					avAcc64Rows4AVX8(wp, ws, v, n, rowStride*4, ap, as)
				} else {
					avAcc64Rows2AVX16(wp, ws, v, n, rowStride*4, ap, as)
				}
			case *uint16:
				if four {
					avAcc64Rows4AVX8F16(wp, ws, v, n, rowStride*2, ap, as)
				} else {
					avAcc64Rows2AVX16F16(wp, ws, v, n, rowStride*2, ap, as)
				}
			}
		}
	}
}
