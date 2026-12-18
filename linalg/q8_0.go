package linalg

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/internal/half"
	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// Q8_0 weights, kept in GGUF's own block layout (ggml's block_q8_0): 34 bytes per 32 weights,
// an f16 scale d (little-endian) followed by 32 int8 codes q, with w = d·q. Wrapping the file's
// mapping directly avoids both the heap copy and the second rounding that widening to per-row
// KindInt8 incurs.
//
// Activations are always quantized per 32 (one int8 scale per group, q4kGroup), whatever group
// the workspace sets, so each activation group meets one weight block:
//
//	dst[m,n] = Σ_g aS[m,g] · d[n,g] · float32(Σ_{k in g} q[k]·aq[k])
//
// The inner sum is exact in int32. The float part accumulates into 8 lanes (group g into lane
// g&7, each product rounded to f32 before the add — no fused multiply-add) and reduces as
// ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)), matching dotLanes8's tree. Every arch kernel is
// bit-identical to dotQ8_0Go.

const (
	q8_0BlockElems = 32
	q8_0BlockBytes = 34
)

// Q8_0RowBytes is the storage one row of cols Q8_0 weights occupies (cols must be a multiple of 32).
func Q8_0RowBytes(cols int) int { return cols / q8_0BlockElems * q8_0BlockBytes }

// Q8_0Native reports whether the Q8_0 kind runs on an arch kernel on this CPU. When false it runs
// the portable Go dot, and a consumer choosing a kind for speed can widen to int8 instead.
func Q8_0Native() bool { return q8_0Native() }

// WrapQ8_0 wraps rows×cols weights already in GGUF Q8_0 layout WITHOUT copying (raw may point into
// an mmap'd file, and the caller keeps it alive). cols must be a positive multiple of 32 and
// len(raw) must be exactly rows·cols/32·34.
func WrapQ8_0(raw []byte, rows, cols int) (WeightMat, error) {
	if rows <= 0 || cols <= 0 || cols%q8_0BlockElems != 0 {
		return WeightMat{}, fmt.Errorf("linalg: WrapQ8_0: shape %dx%d (cols must be a positive multiple of 32)", rows, cols)
	}
	want := shape.Mul(rows, Q8_0RowBytes(cols))
	if want < 0 || len(raw) != want {
		return WeightMat{}, fmt.Errorf("linalg: WrapQ8_0: %d bytes for %dx%d, want %d", len(raw), rows, cols, want)
	}
	return WeightMat{kq: raw, kqKind: kqQ8_0, rows: rows, cols: cols}, nil
}

// Q8_0 returns the raw Q8_0 blocks (ok=false unless this is a Q8_0 WeightMat), aliased, not copied.
func (w *WeightMat) Q8_0() (raw []byte, ok bool) { return w.kquantRaw(kqQ8_0) }

// dequantQ8_0Row writes one row's weights (cols of them) into dst, matching gguf's dequantQ8_0Block
// bit for bit.
func dequantQ8_0Row(row []byte, cols int, dst []float32) {
	nG := cols / q8_0BlockElems
	for b := range nG {
		blk := row[b*q8_0BlockBytes : (b+1)*q8_0BlockBytes]
		d := half.ToF32(u16le(blk[0:]))
		qs := blk[2:34:34]
		out := dst[b*q8_0BlockElems : (b+1)*q8_0BlockElems : (b+1)*q8_0BlockElems]
		for i := range q8_0BlockElems {
			out[i] = float32(int8(qs[i])) * d
		}
	}
}

// dotQ8_0Go is one row's Q8_0 × per-32-int8 dot, the portable reference and every kernel's oracle.
// The arch kernels take activation codes in [-127, 127], the range every quantizer here produces.
// Group g accumulates into lane g&7 with separate float32 multiplications and addition (explicit
// float32 conversions forbid FMA contraction), reduced in the same 8-lane tree as dotLanes8Scalar.
func dotQ8_0Go(row []byte, aq []int8, aS []float32, K int) float32 {
	nG := K / q8_0BlockElems
	var lanes [8]float32
	for g := range nG {
		blk := row[g*q8_0BlockBytes : (g+1)*q8_0BlockBytes]
		d := half.ToF32(u16le(blk[0:]))
		qs := blk[2:34:34]
		a := aq[g*q8_0BlockElems : (g+1)*q8_0BlockElems : (g+1)*q8_0BlockElems]
		var isum int32
		for k := range q8_0BlockElems {
			isum += int32(int8(qs[k])) * int32(a[k])
		}
		lanes[g&7] += float32(float32(aS[g]*d) * float32(isum))
	}
	return ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6])) + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

// matmulQ8_0 computes dst[M, N] = a[M, K] · W[N, K]ᵀ for Q8_0 weights (raw: N rows of
// Q8_0RowBytes(K)), with per-32 int8 activations. Columns fan out over the workspace.
func matmulQ8_0(ws *Workspace, a []float32, raw []byte, dst []float32, M, K, N int) {
	shape.RequireLen("matmulQ8_0", "a", len(a), shape.Mul(M, K))
	shape.RequireLen("matmulQ8_0", "dst", len(dst), shape.Mul(M, N))
	if M == 0 || N == 0 {
		return
	}
	if ws == nil {
		ws = new(Workspace)
	}
	aq, aS, nG := quantizeActGrouped(ws, q4kGroup, a, M, K)
	q8_0PrepScales(ws, aS, M, nG)
	if M*N*K < ws.thr() || N < 2 {
		q8_0DotSpan(raw, aq, aS, dst, M, K, N, nG, 0, N)
		return
	}
	ws.parallel(N, func(n0, n1 int) {
		q8_0DotSpan(raw, aq, aS, dst, M, K, N, nG, n0, n1)
	})
}

type q8_0Op struct {
	Raw []byte
	Dst []float32
	N   int
}

// matmulQ8_0Batch runs several Q8_0 matmuls that share one activation under a single quantization
// and one parallel fan-out across all ops' columns. Bit-identical to calling matmulQ8_0 per op.
func matmulQ8_0Batch(ws *Workspace, a []float32, M, K int, ops []q8_0Op) {
	shape.RequireLen("matmulQ8_0Batch", "a", len(a), shape.Mul(M, K))
	totalN := 0
	for _, op := range ops {
		shape.RequireLen("matmulQ8_0Batch", "dst", len(op.Dst), shape.Mul(M, op.N))
		totalN += op.N
	}
	if M == 0 || totalN == 0 {
		return
	}
	if ws == nil {
		ws = new(Workspace)
	}
	aq, aS, nG := quantizeActGrouped(ws, q4kGroup, a, M, K)
	q8_0PrepScales(ws, aS, M, nG)
	if M*totalN*K < ws.thr() || totalN < 2 {
		for _, op := range ops {
			q8_0DotSpan(op.Raw, aq, aS, op.Dst, M, K, op.N, nG, 0, op.N)
		}
		return
	}
	ws.parallel(totalN, func(g0, g1 int) {
		base := 0
		for _, op := range ops {
			lo, hi := max(g0, base), min(g1, base+op.N)
			if lo < hi {
				q8_0DotSpan(op.Raw, aq, aS, op.Dst, M, K, op.N, nG, lo-base, hi-base)
			}
			base += op.N
		}
	})
}
