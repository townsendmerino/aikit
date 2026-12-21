package linalg

import (
	"fmt"
	"math"
	"sync"

	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// Per-row symmetric int8 weight quantization.
// Each output row (channel) of a [rows, cols] weight matrix gets its own f32
// scale; the symmetric [-127,127] range keeps zero at zero with no zero-point
// bookkeeping. This is the standard per-channel scheme bitsandbytes/GPTQ use.
// Halves memory vs the bf16 checkpoint (and quarters it vs the f32 we widen to
// on load), at a per-row reconstruction error the model tolerates.
//
// The decoder uses weight-only int8: weights are int8, activations stay f32,
// and the int8→f32 widen happens inside the matmul (matmulBTQ8) — the win is
// the 2–4× smaller weight footprint and the memory bandwidth it saves.

// QuantizeRowsInt8 quantizes a [rows, cols] f32 matrix (row-major) to int8
// weights + per-row f32 scales. Reconstruct: W[i,j] ≈ float32(q[i*cols+j]) *
// scales[i]. An all-zero row gets scale 1 (its codes are all zero anyway) —
// see QuantizeRowInt8's doc for why that convention differs from the private
// quantizeRowInt8's, used for activations instead of weights.
func QuantizeRowsInt8(w []float32, rows, cols int) (q []int8, scales []float32) {
	if rows < 0 || cols < 0 {
		panic(fmt.Sprintf("linalg: QuantizeRowsInt8 negative dim (rows=%d cols=%d)", rows, cols))
	}
	shape.RequireExactLen("QuantizeRowsInt8", "w", len(w), shape.Mul(rows, cols))
	q = make([]int8, rows*cols)
	scales = make([]float32, rows)
	for i := range rows {
		scales[i] = QuantizeRowInt8(w[i*cols:(i+1)*cols], q[i*cols:(i+1)*cols])
	}
	return q, scales
}

// quantizeRowInt8Core is the shared max-abs-scale + round-and-clamp
// implementation behind both QuantizeRowInt8 (public, weight/loader-facing)
// and quantizeRowInt8 (private, activation-facing) — the two exist because
// their all-zero-row scale conventions are NOT interchangeable (see each
// wrapper's doc), not because the quantization itself differs. zeroScale is
// what an all-zero row reports; the row's codes are all zero either way.
//
// The two passes are arch-dispatched (maxAbsF32 / quantizeRowScaled): NEON on
// arm64, the scalar reference elsewhere. The scale arithmetic between them —
// s = maxAbs/127 and inv = 1/s, both f32 — stays here so every arch derives the
// same inv from the same maxAbs, and the vector path multiplies by exactly the
// inv the scalar path would. quantizeRowInt8CoreScalar below is the unchanged
// original and the oracle TestQuantizeRowInt8_bitIdenticalToScalar holds the
// dispatched path to.
func quantizeRowInt8Core(row []float32, q []int8, zeroScale float32) (scale float32) {
	maxAbs := maxAbsF32(row)
	if maxAbs == 0 {
		for j := range q {
			q[j] = 0
		}
		return zeroScale
	}
	s := maxAbs / 127.0
	inv := 1.0 / s
	quantizeRowScaled(row, q, inv)
	return s
}

// quantizeRowInt8CoreScalar is the portable reference for quantizeRowInt8Core:
// the pre-vectorization body, kept verbatim as the bit-identity oracle. Its two
// loops define the semantics the SIMD paths must reproduce exactly, including
// the corners: a NaN element is skipped by the abs/max (both comparisons are
// false) and quantizes to 0 (math.Round(NaN) is NaN, neither clamp fires, and
// the float→int8 conversion of NaN is 0 on arm64 and amd64 — FCVTZS and
// CVTTSD2SI both yield a value whose low byte is 0); -0.0 contributes +0 to the
// max; ±Inf elements make maxAbs = +Inf, inv = 0, and every finite element
// quantizes to 0 while the Inf itself is Inf·0 = NaN → 0.
func quantizeRowInt8CoreScalar(row []float32, q []int8, zeroScale float32) (scale float32) {
	maxAbs := maxAbsF32Scalar(row, 0)
	if maxAbs == 0 {
		for j := range q {
			q[j] = 0
		}
		return zeroScale
	}
	s := maxAbs / 127.0
	inv := 1.0 / s
	quantizeRowScaledScalar(row, q, inv)
	return s
}

// maxAbsF32Scalar continues a running max of |v| over row from maxAbs, exactly
// as the original abs/max pass did: `if v < 0 { v = -v }; if v > maxAbs {...}`.
// NaN never wins either comparison and so is skipped; -0.0 is not < 0 and not
// > maxAbs, so it never becomes the max. Max is exact and order-independent, so
// the NEON reduction (which folds the row in a different order) returns the same
// float32 for any input — the only case that needs care is NaN, and FMAXNM skips
// quiet NaNs the same way these comparisons do.
func maxAbsF32Scalar(row []float32, maxAbs float32) float32 {
	for _, v := range row {
		if v < 0 {
			v = -v
		}
		if v > maxAbs {
			maxAbs = v
		}
	}
	return maxAbs
}

// quantizeRowScaledScalar is the original round-and-clamp pass:
// q[j] = int8(clamp(round(float64(v*inv)), -127, 127)). v*inv is ONE f32 multiply
// (both operands float32); the widening to f64 is exact, so math.Round here is
// round-to-nearest-ties-away applied to the f32 product — which is exactly what
// FCVTAS computes on the f32 value directly.
func quantizeRowScaledScalar(row []float32, q []int8, inv float32) {
	for j, v := range row {
		x := math.Round(float64(v * inv))
		if x > 127 {
			x = 127
		} else if x < -127 {
			x = -127
		}
		q[j] = int8(x)
	}
}

// QuantizeRowInt8 quantizes one f32 row into q (len cols) and returns its scale —
// the single-row core of QuantizeRowsInt8 (bit-identical), exposed so a loader can
// quantize each row as it is dequantized, without buffering the whole f32 matrix.
//
// An all-zero row gets scale 1, NOT 0 — the opposite of quantizeRowInt8's
// convention below, deliberately: this is the public, loader-facing entry point
// (weight rows via QuantizeRowsInt8; query/index vectors via ann's int8 HNSW and
// FlatI8), where no caller treats a returned scale as a sentinel, so 1 keeps it
// reading as an ordinary nonzero scale rather than risking surprising a future
// caller that checks for exactly 0.
//
// Output contract: overwrites q; do not pre-zero. Covers q[:len(row)]; the row's scale is the return value.
func QuantizeRowInt8(row []float32, q []int8) (scale float32) {
	return quantizeRowInt8Core(row, q, 1)
}

// DequantizeRowInt8 reconstructs one row into dst: dst[j] = float32(q[j])*scale.
// Used for the tied embedding lookup when the table is stored int8.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:len(q)].
//
// len(dst) >= len(q) is checked in every build: the AVX2/NEON kernel writes len(q) floats through &dst[0] with no bound of its
// own, so a short dst would be a heap overwrite, and q comes from a model file.
func DequantizeRowInt8(q []int8, scale float32, dst []float32) {
	shape.RequireLen("DequantizeRowInt8", "dst", len(dst), len(q))
	dequantRowInt8(dst, q, scale)
}

// matmulBTQ8 computes dst[M,N] = a[M,K] · bᵀ where b is the [N,K] matrix stored
// as int8 rows bQ + per-row f32 scales bScales (b[j,k] ≈ float32(bQ[j,k]) *
// bScales[j]). Each output row is widened int8→f32 into a reused scratch buffer
// via the SIMD dequantRowInt8 (AVX2/NEON — see q8Span, P2/2f0c65f), then the SIMD
// dotF32 kernel (AVX2/NEON — the primitive MatmulBT uses) runs over the whole row
// and the per-row scale is applied at write-back. Both the widen and the
// multiply-accumulate are vectorized; only the O(1)-per-row scale-and-store stays
// scalar. The scratch is one widened row wide — eight on arm64, where q8Span runs
// eight columns through dotNEON8x4 at once (q8span_arm64.go) — and pooled across
// calls on the parallel path. Parallelized over the N columns.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTQ8(a []float32, bQ []int8, bScales []float32, dst []float32, M, K, N int) {
	var ws Workspace
	matmulBTQ8Into(&ws, a, bQ, bScales, dst, M, K, N)
}

// matmulBTQ8Into is matmulBTQ8 through a Workspace: the SERIAL path (the decode
// case, M=1 below the parallel threshold — ~168 such calls per token) takes its
// widened-weight-row scratch from ws.deqBuf and allocates nothing after warm-up,
// instead of the K-wide make per call the wrapper did. The parallel path takes a
// per-worker scratch from a sync.Pool (the workers can't share ws's single
// buffer), so it too stops allocating once warm. Output is byte-identical
// (audit #14; TestQ8Span8Cols_bitIdenticalToColumnForm for the arm64 span).
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTQ8Into(ws *Workspace, a []float32, bQ []int8, bScales []float32, dst []float32, M, K, N int) {
	checkMatmulQ8("matmulBTQ8", len(a), len(bQ), len(bScales), len(dst), M, K, N)
	if M*N*K < ws.thr() || N < 2 {
		q8Span(a, bQ, bScales, dst, M, K, N, 0, N, ws.deqBuf(q8SpanScratchLen(M, K)))
		return
	}
	ws.parallel(N, func(j0, j1 int) {
		// Per-worker widened-row scratch from a pool rather than a make per call:
		// the parallel path used to allocate K floats per worker per matmul (~16
		// MB/token on the 1.5B in int8 mode), and the arm64 span now wants eight
		// rows of it (task-simd-audit.md S-07).
		deq := q8SpanScratchGet(q8SpanScratchLen(M, K))
		q8Span(a, bQ, bScales, dst, M, K, N, j0, j1, *deq)
		q8SpanScratchPut(deq)
	})
}

// q8SpanScratchPool recycles the parallel path's per-worker widened-row scratch.
var q8SpanScratchPool sync.Pool

func q8SpanScratchGet(n int) *[]float32 {
	p, _ := q8SpanScratchPool.Get().(*[]float32)
	if p == nil || cap(*p) < n {
		s := make([]float32, n)
		p = &s
	}
	*p = (*p)[:n]
	return p
}

func q8SpanScratchPut(p *[]float32) { q8SpanScratchPool.Put(p) }

// q8SpanColumn is the single-column form of q8Span — the definition of matmulBTQ8's
// arithmetic, and what every arch ran for every column before the arm64 8-column
// span (q8span_arm64.go) — kept as the remainder path there and the whole path
// elsewhere (q8span_other.go). It widens weight row j to f32 ONCE into deq and
// reuses it across all M activation rows (column-outer; the O(K) widen dominates
// the vectorized dot at prefill). Each dst[i,j] is an independent
// dotF32(arow_i, deq_j)·scale_j.
func q8SpanColumn(a []float32, bQ []int8, bScales, dst []float32, M, K, N, j int, deq []float32) {
	bq := bQ[j*K : j*K+K]
	// SIMD int8→f32 widen (was a scalar convert loop the compiler does not vectorize; at
	// M=1 on the LM head it is ~68% of this function — P2). BIT-IDENTICAL by construction:
	// dequantRowInt8 is a per-element widen×scale with no reassociation, and scale 1.0 is
	// an exact IEEE-754 multiply, so deq matches float32(bq[k]) byte-for-byte. The row
	// scale s stays applied AFTER the dot, unchanged — nothing reassociates.
	dequantRowInt8(deq, bq, 1.0)
	s := bScales[j]
	for i := range M {
		dst[i*N+j] = dotF32(a[i*K:i*K+K], deq) * s
	}
}

// dotI8Scalar returns Σ a[i]*b[i] as an int32 over two int8 vectors (the products
// fit: 127*127*K stays well within int32 for transformer K). It is the portable
// reference and the tail/fallback for the SIMD dotI8 dispatcher (see the per-arch
// quant_i8_*.go).
func dotI8Scalar(a, b []int8) int32 {
	var s int32
	for k := range a {
		s += int32(a[k]) * int32(b[k])
	}
	return s
}

// quantizeRowInt8 dynamically quantizes one f32 activation row to int8 with a
// single symmetric scale (maxabs/127). Returns the codes (into dst) and the
// scale.
//
// An all-zero row gets scale 0, NOT 1 — the opposite of the public
// QuantizeRowInt8's convention above, deliberately: 0 here is a load-bearing
// SENTINEL, not just "the natural zero". Every caller of this function feeds
// its result straight into an aScales slice that MatmulBTW8A8Pre/Batch/W4A8's
// w8a8Span checks with `if aScales[i] == 0` to skip an all-zero activation
// row's entire inner loop, rather than compute a redundant all-zero dot. Do
// not reuse QuantizeRowInt8 here — its scale of 1 would silently defeat that
// fast path (the output would still be correct, just slower, since the codes
// are zero either way — but the two are not interchangeable).
func quantizeRowInt8(a []float32, dst []int8) (scale float32) {
	return quantizeRowInt8Core(a, dst, 0)
}

// matmulBTW8A8 computes dst[M,N] = a[M,K] · bᵀ as full int8×int8→int32 (W8A8):
// the f32 activation row is quantized to int8 on the fly (dynamic per-row scale),
// the integer dot accumulates in int32, and the result is rescaled by the
// activation scale × the per-row weight scale. Unlike matmulBTQ8 (weight-only
// int8, f32 activations) this also quantizes the activations, so it is lossier —
// the tradeoff for an integer kernel. Parallelized over the N columns.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTW8A8(a []float32, bQ []int8, bScales []float32, dst []float32, M, K, N int) {
	var ws Workspace
	matmulBTW8A8Into(&ws, a, bQ, bScales, dst, M, K, N)
}

// matmulBTW8A8Into is matmulBTW8A8 with caller-supplied scratch, so a steady-
// state decode loop allocates nothing. It also quantizes each activation row
// ONCE (into ws) rather than once per worker — the old code re-quantized the
// same row in every parallel chunk and allocated a scratch buffer per worker,
// which was the bulk of decode alloc_space. Output is bit-identical to
// matmulBTW8A8 (same quantizeRowInt8 / dotI8 / rescale, just hoisted).
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTW8A8Into(ws *Workspace, a []float32, bQ []int8, bScales []float32, dst []float32, M, K, N int) {
	checkMatmulQ8("matmulBTW8A8", len(a), len(bQ), len(bScales), len(dst), M, K, N)
	if g := actGroupFor(ws); g > 0 {
		matmulW8A8Grouped(ws, g, a, bQ, bScales, dst, M, K, N) // actgroup.go
		return
	}
	aq := ws.int8Buf(M * K)
	aScales := ws.f32Buf(M)
	quantizeActivationsInto(aq, aScales, a, M, K)
	MatmulBTW8A8Pre(ws, aq, aScales, bQ, bScales, dst, M, K, N)
}

// QuantizeActivationsInto quantizes a's M rows of K floats to int8 with a per-row
// symmetric (max/127) scale — the same dynamic activation quantization
// matmulBTW8A8Into does internally, exposed so a caller that reuses one activation
// across many weight blocks quantizes it ONCE. aq must be len ≥ M*K, scales ≥ M.
// (A paged FlatI8 scan reuses the query across ~9766 blocks; re-quantizing it in
// every block cost ~52 ms/query at 10M vectors — lens §3.5.)
// quantizeRowsInto quantizes a's M rows into aq/aScales, splitting the rows
// across cores when there are enough elements to pay for the spawn.
//
// WHY THIS EXISTS (audit M-03). Every W8A8/W4A8 entry quantized all M rows in a
// plain loop on the CALLING goroutine and only then fanned the matmul out across
// columns — so at prefill, where M is 512+, six to eight cores idled through the
// entire quantise. It is 16,640 elements per 1.5B layer per token, ~2.4 ns each
// on a scalar (amd64) arm: on the order of 11-16% of an amd64 prefill, and
// comparable per q/k/v call to the tiled matmul it precedes. On arm64 the NEON
// pass makes it ~1.3%, so this matters far more off arm64 — but the split is
// free on both.
//
// Bit-identical on either path: each row's max-abs and scaled round depend only
// on that row, so splitting by row re-associates nothing.
//
// width is the caller's Workspace fan-out cap (0 to inherit the global).
func quantizeRowsInto(aq []int8, aScales []float32, a []float32, M, K, width int) {
	if M < 2 || int64(M)*int64(K) < quantRowsParallelMinElems {
		for i := range M {
			aScales[i] = quantizeRowInt8(a[i*K:i*K+K], aq[i*K:i*K+K])
		}
		return
	}
	parallelSpawnCols(M, resolveWidth(width), func(i0, i1 int) {
		for i := i0; i < i1; i++ {
			aScales[i] = quantizeRowInt8(a[i*K:i*K+K], aq[i*K:i*K+K])
		}
	})
}

// quantRowsParallelMinElems is the M*K element count at/above which splitting
// the quantise pays for the goroutine spawn. A spawn is ~µs against a pass that
// runs at ~0.2 ns/element (NEON) to ~2.4 ns/element (scalar), so this wants to
// sit well above the decode shapes (M=1) and well below a prefill row batch.
const quantRowsParallelMinElems = 1 << 16

// QuantizeActivationsInto writes into a caller's buffer; its output contract:
// Output contract: overwrites aq and scales; do not pre-zero. Cover aq[:M*K] and scales[:M] (one scale per row).
func quantizeActivationsInto(aq []int8, scales []float32, a []float32, M, K int) {
	if len(aq) < M*K || len(scales) < M || len(a) < M*K {
		panic("linalg: QuantizeActivationsInto short buffer")
	}
	quantizeRowsInto(aq, scales, a, M, K, 0)
}

// SumActGroupsInto computes, for each of M already-quantized int8 activation
// rows, the per-group sum Σ_{k in group g} int32(aq[k]) over K elements split
// into ⌈K/group⌉ groups (the final group ragged when group doesn't divide K).
// sumAct must be len ≥ M*nGroups.
//
// This is the W4A8 uncentered-nibble correction term's input: reconstructing a
// weight nibble as (nib-8) instead of nib costs two vector subtracts per group
// in the decode-time hot loop; the algebraic identity Σ(nib_k-8)·act_k =
// Σnib_k·act_k - 8·Σact_k moves that cost here instead, computed ONCE per
// token and reused across every output row a W4A8 matmul evaluates (the
// activation is the same for all N columns of one M=1 GEMV) — see
// docs/task-w4a8-neon-bandwidth.md (goinfer) for the full rationale.
//
// Output contract: overwrites sumAct; do not pre-zero. Every group sum is recomputed from aq.
func sumActGroupsInto(sumAct []int32, aq []int8, M, K, group int) {
	requirePositiveGroup("SumActGroupsInto", group)
	nGroups := (K + group - 1) / group
	if len(sumAct) < M*nGroups || len(aq) < M*K {
		panic("linalg: SumActGroupsInto short buffer")
	}
	for i := range M {
		row := aq[i*K : i*K+K]
		out := sumAct[i*nGroups : i*nGroups+nGroups]
		for g := range nGroups {
			ks := g * group
			ke := min(ks+group, K)
			var s int32
			for _, v := range row[ks:ke] {
				s += int32(v)
			}
			out[g] = s
		}
	}
}

// MatmulBTW8A8Pre is matmulBTW8A8Into with the activations ALREADY quantized (aq +
// aScales from QuantizeActivationsInto) — it skips the per-call requantization.
// Bit-identical to matmulBTW8A8Into given the same aq/aScales (same w8a8Span / dotI8
// / rescale). For a paged scan that reuses one query across thousands of weight
// blocks: quantize once, call this per block.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func MatmulBTW8A8Pre(ws *Workspace, aq []int8, aScales []float32, bQ []int8, bScales, dst []float32, M, K, N int) {
	if len(aq) < M*K || len(aScales) < M || len(bQ) < N*K || len(bScales) < N || len(dst) < M*N {
		panic("linalg: MatmulBTW8A8Pre short buffer")
	}
	// Serial fast-path calls the named span directly (no closure → no heap
	// escape → zero alloc, the steady-state decode case). Only the parallel
	// branch pays a closure allocation, where it's noise next to the goroutines.
	if M*N*K < ws.thr() || N < 2 {
		w8a8Span(aq, aScales, bQ, bScales, dst, M, K, N, 0, N)
		return
	}
	ws.parallel(N, func(j0, j1 int) {
		w8a8Span(aq, aScales, bQ, bScales, dst, M, K, N, j0, j1)
	})
}

// w8a8Span computes output columns [j0,j1) for every row: dst[i,j] =
// dotI8(aq[i], bQ[j]) · aScales[i] · bScales[j]. A named function (not a
// closure) so the serial caller invokes it without a heap allocation.
//
// Column-outer: each weight row bj is loaded once and reused across all M
// activation rows (served from L1/L2 for rows 2..M instead of re-streamed from
// RAM). Decode is bandwidth-bound and weights dominate, so at M>1 (speculative
// verify's M=K, prefill, the encoder) this streams the weight matrix once
// rather than M times. M=1 is bit-identical to the old row-outer order (one i
// iteration), so the single-token decode hot path is unchanged. The output of
// each dst[i,j] is the same float32 expression regardless of loop order —
// bit-identical for any M.
func w8a8Span(aq []int8, aScales []float32, bQ []int8, bScales, dst []float32, M, K, N, j0, j1 int) {
	// ONE COLUMN OF B AT A TIME, CONTIGUOUS. This is not the naive form; it is the
	// form that was measured to be faster at the shapes that matter.
	//
	// v1.17.0 shipped an eight-column version: dotI8Cols8 scores columns j..j+7
	// against one widened a-row, so the a-row is widened once per group instead of
	// once per column. That is a real arithmetic saving — 39.1 → 53.9 GMAC/s in
	// isolation — and it was measured at ONE shape, K=768 with a small N, where it
	// is worth about +30%.
	//
	// What that shape hid is that the two forms walk memory differently. This loop
	// reads B strictly linearly. The eight-column form advances EIGHT streams K
	// bytes apart, and the hardware prefetcher does much worse on that as soon as B
	// stops fitting in cache. Measured on nvidia-rtx2070s (Ryzen 7 3700X, 32 MB L3),
	// eight-column against this one, parallel dispatch, M=1:
	//
	//     K=768   N=8192     -31%   B is 6 MB, cache-resident  -> the win I shipped
	//     K=768   N=200000    +3.5%  B is 154 MB, streamed     -> aikit's own ANN path
	//     K=3584  N=18944     +5%    B is 68 MB, streamed      -> a 7B model's FFN
	//     K=1536  N=18944    +49%    (serial; worst case seen)
	//
	// So it wins when B is cache-resident and loses when B is streamed, and both
	// production callers — FlatI8's CPU scan over a real corpus, and goinfer's decode
	// — are in the streaming regime. goinfer measured ~3% end-to-end on decode from
	// exactly this.
	//
	// NOT REPLACED WITH A SIZE THRESHOLD, deliberately. A "use the wide kernel when
	// B fits in L3" constant is precisely the shape of the three constants this
	// campaign already found stale (gemmTileMinM, topkMinBatch, the GEMV warp width):
	// correct when measured, silently wrong once something around it changes. The
	// arithmetic saving is real and worth having, but it needs a form that does not
	// trade the access pattern for it — widening the a-row ONCE per span into an
	// int16 scratch and keeping this linear walk would get both. That is the redo,
	// and BenchmarkW8A8SpanShapes exists so it cannot be evaluated at one shape again.
	//
	// The eight-column kernel itself (dotI8Cols8, dotI8x8AVX2 and their tests) is
	// DELETED rather than left sitting unused: it is recoverable from v1.17.0, the
	// redo wants a different shape of kernel anyway, and unused assembly with no
	// caller is exactly the kind of machinery this repo does not keep.
	// S-01b (docs/task-simd-audit.md): on arm64 at M>=4 a register-blocked tile
	// takes the largest 4-row-by-4-column rectangle of this span, and the two
	// leftover strips fall to the loop below unchanged. Off arm64, or at M<4, or
	// without DotProd, w8a8TileRect claims nothing and the first call below is
	// the whole span — byte-for-byte the code that shipped before the tile.
	mTiled, jTiled := w8a8TileRect(aq, aScales, bQ, bScales, dst, M, K, N, j0, j1)
	if mTiled < M {
		w8a8SpanRows(aq, aScales, bQ, bScales, dst, K, N, mTiled, M, j0, j1)
	}
	if mTiled > 0 && jTiled < j1 {
		w8a8SpanRows(aq, aScales, bQ, bScales, dst, K, N, 0, mTiled, jTiled, j1)
	}
}

// w8a8SpanRows is w8a8Span's kernel over an explicit row range as well as a
// column range: dst[i,j] for i in [i0,i1), j in [j0,j1). The column-outer,
// row-inner order and the linear walk of B are the shape the long comment above
// argues for, and are unchanged — this is a factoring, not a rewrite, so that the
// tile's leftover strips run exactly the code the whole span used to run.
func w8a8SpanRows(aq []int8, aScales []float32, bQ []int8, bScales, dst []float32, K, N, i0, i1, j0, j1 int) {
	// An empty ROW range still costs a full walk of the column range without this
	// — the outer loop's slice construction and scale load are not free, and on
	// the tile-declines path (M<4, i.e. every decode call) that walk is pure
	// waste. perfgate caught exactly this as an 8-15.5% regression on the M=1
	// shapes; the correctness tests could not, because the result is right.
	if i0 >= i1 {
		return
	}
	for j := j0; j < j1; j++ {
		bj := bQ[j*K : j*K+K]
		bScale := bScales[j]
		for i := i0; i < i1; i++ {
			if aScales[i] == 0 {
				dst[i*N+j] = 0
				continue
			}
			dst[i*N+j] = float32(dotI8(aq[i*K:i*K+K], bj)) * aScales[i] * bScale
		}
	}
}

// w8a8Op is one weight matrix in a batched W8A8 matmul: BQ is the [N,K] int8
// weights (row-major, used in place — NOT copied), Scales the [N] per-row
// weight scales, Dst the [M,N] output. N is the column count.
type w8a8Op struct {
	BQ     []int8
	Scales []float32
	Dst    []float32
	N      int
}

// matmulBTW8A8Batch runs several W8A8 matmuls that share the SAME activation
// a[M,K] — fused q/k/v or gate/up — in ONE parallel region: the activation is
// quantized once and the goroutine fork/join is amortized across every op's
// columns (the concatenated [0, ΣN) column space is split across workers),
// instead of one quantize + one fork/join per matmul. The weights stay in
// place, so a consumer that aliases int8 weights zero-copy (goinfer's prequant
// path) gets the dispatch reduction with NO concat copy.
//
// Numerically identical to calling matmulBTW8A8Into once per op.
//
// Output contract: overwrites each op's Dst; do not pre-zero. Covers Dst[:M*op.N] of every op.
func matmulBTW8A8Batch(ws *Workspace, a []float32, M, K int, ops []w8a8Op) {
	if len(ops) == 0 {
		return
	}
	// Validate every op BEFORE the fan-out: w8a8BatchSpan indexes op.BQ/Scales/Dst
	// inside ws.parallel goroutines, where an out-of-range access is an
	// unrecoverable panic (the M2 hazard). Checking here makes it a recoverable,
	// caller-side panic — same as the non-batch W8A8 path.
	totalN := 0
	for _, op := range ops {
		checkMatmulQ8("MatmulBTBatchInto", len(a), len(op.BQ), len(op.Scales), len(op.Dst), M, K, op.N)
		totalN += op.N
	}
	if g := actGroupFor(ws); g > 0 {
		matmulW8A8GroupedBatch(ws, g, a, ops, M, K, totalN)
		return
	}
	aq := ws.int8Buf(M * K)
	aScales := ws.f32Buf(M)
	quantizeRowsInto(aq, aScales, a, M, K, ws.width)
	if M*totalN*K < ws.thr() || totalN < 2 {
		w8a8BatchSpan(aq, aScales, ops, M, K, 0, totalN)
		return
	}
	ws.parallel(totalN, func(g0, g1 int) {
		w8a8BatchSpan(aq, aScales, ops, M, K, g0, g1)
	})
}

// w8a8BatchSpan computes the [g0,g1) slice of the ops' concatenated column
// space, mapping each global column back to its op and local column. Named
// (not a closure) so the serial caller pays no allocation.
func w8a8BatchSpan(aq []int8, aScales []float32, ops []w8a8Op, M, K, g0, g1 int) {
	base := 0
	for _, op := range ops {
		lo, hi := max(g0, base), min(g1, base+op.N) // this op's slice of [g0,g1)
		if lo < hi {
			// Hand this op's column slice to w8a8Span rather than re-implementing
			// its inner loop, so the batched shape gets the S-01b tile at M>=4
			// exactly as the unbatched span does. This used to be its own
			// column-outer loop over dotI8, which meant the tile — built for the
			// int8int8 prefill shape — was reached by down-proj (unbatched) and
			// bypassed by q‖k‖v and gate‖up (batched), i.e. 69% of a 1.5B layer's
			// MACs took the per-pair GEMV. w4a8BatchOp already routes through its
			// span for this reason; this is the W8A8 twin of that (audit M-01).
			//
			// Bit-identity is free: w8a8SpanRows computes the same
			// float32(dotI8(...)) * aScales[i] * bScale with the same zero-scale
			// short-circuit, and the tile accumulates in int32.
			// TestMatmulBTW8A8_MConsistent is the gate.
			w8a8Span(aq, aScales, op.BQ, op.Scales, op.Dst, M, K, op.N, lo-base, hi-base)
		}
		base += op.N
	}
}

// Group-wise symmetric int4 weight quantization. Per-ROW int8 is too coarse at
// 4 bits, so each row is split into groups
// of `group` consecutive input features (along K), and each group gets its own
// f32 scale: W[i, g*group+e] ≈ (nibble-8) * scale[i,g], with the nibble a 4-bit
// code in [1,15] (8 = zero, symmetric range [-7,7]). Two nibbles pack per byte
// (even k = low nibble, odd k = high). At group 32 this is ~0.625 byte/element
// (4-bit code + the per-group scale amortized), ≈ 6.4× smaller than f32 and
// ~1.6× smaller than per-row int8 — the footprint that fits a 7B-class model in
// laptop RAM. The matmul (matmulBTQ4) dequantizes per group inside the inner
// loop; activations stay f32.

// requirePositiveGroup refuses a group size below 1 by name, before any ⌈K/group⌉ divides
// by it.
func requirePositiveGroup(fn string, group int) {
	if group <= 0 {
		panic(fmt.Sprintf("linalg: %s: group must be > 0, got %d", fn, group))
	}
}

// groupsFor returns the number of groups a K-wide row splits into (the final
// group is ragged when group does not divide K) and the packed bytes per row.
func groupsFor(cols, group int) (nGroups, bytesPerRow int) {
	return (cols + group - 1) / group, (cols + 1) / 2
}

// QuantizeGroupsInt4 quantizes a [rows, cols] f32 matrix (row-major) to packed
// 4-bit codes + per-group f32 scales. Reconstruct: W[i, k] ≈ (nibble(i,k)-8) *
// scales[i*nGroups + k/group]. An all-zero group gets scale 1 (codes all 8).
func QuantizeGroupsInt4(w []float32, rows, cols, group int) (packed []byte, scales []float32) {
	if rows < 0 || cols < 0 {
		panic(fmt.Sprintf("linalg: QuantizeGroupsInt4 negative dim (rows=%d cols=%d)", rows, cols))
	}
	requirePositiveGroup("QuantizeGroupsInt4", group)
	shape.RequireExactLen("QuantizeGroupsInt4", "w", len(w), shape.Mul(rows, cols))
	nGroups, bpr := groupsFor(cols, group)
	packed = make([]byte, rows*bpr)
	scales = make([]float32, rows*nGroups)
	for i := range rows {
		QuantizeGroupInt4Row(w[i*cols:(i+1)*cols], cols, group, packed[i*bpr:(i+1)*bpr], scales[i*nGroups:(i+1)*nGroups])
	}
	return packed, scales
}

// QuantizeGroupInt4Row quantizes one f32 row into packed (len (cols+1)/2) +
// per-group scales (len ⌈cols/group⌉) — the single-row core of QuantizeGroupsInt4
// (bit-identical), exposed so a loader can quantize each row as it is dequantized,
// without buffering the whole f32 matrix.
//
// Output contract: overwrites scales[:⌈cols/group⌉] and every nibble of packed that
// holds a weight; do not pre-zero. The ONE exception is the pad nibble: when cols is
// odd, the high nibble of packed[(cols-1)/2] holds no weight, and the tail write
// (packed[bi] &^ 0x0F | nib) preserves it rather than clearing it. So it comes out
// as it went in — zero it first (a fresh make already is) only when cols is odd, or
// the row's bytes are not reproducible, which breaks any byte-identity comparison or
// hash of packed. Nothing reads the pad nibble. Pinned by
// TestOutputContract_quantizeGroupInt4RowPadNibble.
func QuantizeGroupInt4Row(row []float32, cols, group int, packed []byte, scales []float32) {
	requirePositiveGroup("QuantizeGroupInt4Row", group)
	if cols <= 0 {
		return
	}
	nGroups := (cols + group - 1) / group
	_ = scales[nGroups-1]
	_ = row[cols-1]
	_ = packed[(cols-1)/2]
	if int4WeightScheme != "" {
		for g := range nGroups {
			ks, ke := g*group, min((g+1)*group, cols)
			scales[g] = quantizeInt4GroupAlt(row, ks, ke, packed) // int4scheme.go
		}
		return
	}
	for g := range nGroups {
		ks := g * group
		ke := min(ks+group, cols)
		// A group that starts on a byte boundary and is a whole number of kernel blocks goes through the vector
		// kernel: its max is maxAbsF32's (exact, so the fold order cannot show), its scale and inverse are the scalar's
		// two float32 divisions, and the kernel rounds and packs as quantizeInt4GroupScalar does
		// (TestQuantizeInt4Block_matchesScalar). Every other group, and every group on an arch with no kernel, is scalar.
		if int4GroupHasKernel(ks, ke-ks) {
			maxAbs := maxAbsF32(row[ks:ke])
			s := float32(1)
			if maxAbs > 0 {
				s = maxAbs / 7
			}
			scales[g] = s
			quantizeInt4Block(row[ks:ke], packed[ks/2:ke/2], 1.0/s)
			continue
		}
		scales[g] = quantizeInt4GroupScalar(row, ks, ke, packed)
	}
}

// quantizeGroupInt4RowScalar is QuantizeGroupInt4Row's default scheme with every group quantized by the scalar body:
// the oracle the vector kernels are held to, byte for byte (TestQuantizeGroupInt4Row_matchesReference).
func quantizeGroupInt4RowScalar(row []float32, cols, group int, packed []byte, scales []float32) {
	if cols <= 0 {
		return
	}
	nGroups := (cols + group - 1) / group
	for g := range nGroups {
		ks := g * group
		scales[g] = quantizeInt4GroupScalar(row, ks, min(ks+group, cols), packed)
	}
}

// quantizeInt4GroupScalar quantizes row[ks:ke] as one group into its nibbles of packed (nibble k/2, low for even k)
// and returns the group's scale: max|x|/7 over the group, NaN skipped, or 1 for an all-zero group. Each weight is
// clamp(roundInt4(x * (1/scale)), -7, 7) + 8. It never writes a nibble outside [ks, ke), which is the pad-nibble
// contract of QuantizeGroupInt4Row.
func quantizeInt4GroupScalar(row []float32, ks, ke int, packed []byte) float32 {
	if ke > ks {
		_ = row[ke-1]
		_ = packed[(ke-1)/2]
	}
	var maxAbs float32
	for k := ks; k < ke; k++ {
		v := row[k]
		if v < 0 {
			v = -v
		}
		if v > maxAbs {
			maxAbs = v
		}
	}
	s := float32(1)
	if maxAbs > 0 {
		s = maxAbs / 7
	}
	inv := 1.0 / s
	k := ks
	if k&1 == 1 && k < ke {
		q := roundInt4(row[k] * inv)
		if q > 7 {
			q = 7
		} else if q < -7 {
			q = -7
		}
		nib := byte(q + 8)
		bi := k / 2
		packed[bi] = (packed[bi] &^ 0xF0) | (nib << 4)
		k++
	}
	for ; k+1 < ke; k += 2 {
		q0 := roundInt4(row[k] * inv)
		if q0 > 7 {
			q0 = 7
		} else if q0 < -7 {
			q0 = -7
		}
		q1 := roundInt4(row[k+1] * inv)
		if q1 > 7 {
			q1 = 7
		} else if q1 < -7 {
			q1 = -7
		}
		packed[k/2] = (byte(q0+8) & 0x0F) | (byte(q1+8) << 4)
	}
	if k < ke {
		q := roundInt4(row[k] * inv)
		if q > 7 {
			q = 7
		} else if q < -7 {
			q = -7
		}
		nib := byte(q + 8)
		bi := k / 2
		packed[bi] = (packed[bi] &^ 0x0F) | (nib & 0x0F)
	}
	return s
}

// DequantizeRowInt4 reconstructs one row into dst[:cols] from its packed nibbles
// and per-group scales (both already sliced to the row). Used for the tied
// embedding lookup when the table is stored int4.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:cols].
func DequantizeRowInt4(packed []byte, scales []float32, group, cols int, dst []float32) {
	requirePositiveGroup("DequantizeRowInt4", group)
	checkDequantInt4(packed, scales, group, cols, dst)
	if cols <= 0 {
		return
	}
	_ = dst[cols-1]
	_ = packed[(cols-1)/2]
	nGroups := (cols + group - 1) / group
	_ = scales[nGroups-1]
	// Group-outer / element-inner, nibble pairs unrolled.
	//
	// The flat form — `dst[k] = float32(int(nib)-8) * scales[k/group]` — costs a
	// HARDWARE INTEGER DIVIDE per element: `group` is a runtime parameter, so the
	// compiler cannot strength-reduce `k/group` and emits IDIVQ (amd64) / SDIV
	// (arm64). Measured on a Ryzen 7 3700X with the divisor genuinely runtime-valued:
	// 15,461 ns → 3,186 ns for a 4096-column row, **4.85×**.
	//
	// ⚠️ BENCHMARKING NOTE, learned the hard way. A benchmark that passes `group` as a
	// CONSTANT measures nothing: the compiler folds the divisor, strength-reduces the
	// division away, and the "before" case looks ~5× faster than it really is — which
	// is exactly backwards. `group` must be a runtime variable, and the callee must
	// not inline into the benchmark, or this optimisation appears to be a regression.
	//
	// Not a cold path: q4Span calls it once per weight row (matmulBTQ4 pays it N×K
	// times — the CHANGELOG attributes ~72% of int4 decode to the f32 dequant), and it
	// is WeightMat.Row's int4 path, i.e. the tied-embedding lookup on every token.
	//
	// Same products in the same order ⇒ BIT-IDENTICAL.
	k := 0
	for g := 0; k < cols; g++ {
		s := scales[g]
		end := min(k+group, cols)
		if end > k {
			_ = dst[end-1]
			_ = packed[(end-1)/2]
		}
		// A group may START on an odd k when `group` is odd, in which case this
		// element is the HIGH nibble of a byte whose low nibble belongs to the
		// PREVIOUS group — and a different scale. Peel it so the pair loop can assume
		// k is even; fusing across that boundary would apply the wrong scale.
		if k&1 == 1 && k < end {
			dst[k] = float32(int(packed[k/2]>>4)-8) * s
			k++
		}
		// k even: both nibbles of packed[k/2] belong to this group.
		for ; k+7 < end; k += 8 {
			b0 := packed[k/2]
			b1 := packed[k/2+1]
			b2 := packed[k/2+2]
			b3 := packed[k/2+3]
			dst[k] = float32(int(b0&0x0F)-8) * s
			dst[k+1] = float32(int(b0>>4)-8) * s
			dst[k+2] = float32(int(b1&0x0F)-8) * s
			dst[k+3] = float32(int(b1>>4)-8) * s
			dst[k+4] = float32(int(b2&0x0F)-8) * s
			dst[k+5] = float32(int(b2>>4)-8) * s
			dst[k+6] = float32(int(b3&0x0F)-8) * s
			dst[k+7] = float32(int(b3>>4)-8) * s
		}
		for ; k+1 < end; k += 2 {
			b := packed[k/2]
			dst[k] = float32(int(b&0x0F)-8) * s
			dst[k+1] = float32(int(b>>4)-8) * s
		}
		// Trailing single element (k even): the low nibble.
		if k < end {
			dst[k] = float32(int(packed[k/2]&0x0F)-8) * s
			k++
		}
	}
}

// matmulBTW4A8 computes dst[M,N] = a[M,K] · bᵀ as int4 WEIGHTS × int8
// ACTIVATIONS — the int4 analogue of matmulBTW8A8, and the fast M=1 (decode)
// path that matmulBTQ4 can't be. b is group-wise int4 (w4 nibbles + wScales per
// group, QuantizeGroupsInt4 layout); the f32 activations are dynamically
// quantized to int8 per row (per-row scale, like matmulBTW8A8).
//
// Each output is one fused dotW4A8 call that streams the whole weight row in the
// integer domain — unpack each int4 group to int8 (nibble−8), int8×int8 SDOT
// into int32, fold in the group's weight scale — with NO per-weight f32 dequant
// and NO per-group Go↔asm transition (the arm64 kernel loops groups internally).
// That is what keeps it fast at M=1: matmulBTQ4 spends ~72% of decode in the f32
// dequant, which the column-outer M-reuse can only amortize at M>1; W4A8 removes
// the dequant outright. Lossier than matmulBTQ4 (activations are int8, not f32)
// — the W8A8 tradeoff — so it's the explicit-opt-in kernel for RAM-constrained
// int4 CPU decode, not a drop-in for the f32-activation path.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTW4A8(a []float32, w4 []byte, wScales []float32, dst []float32, M, K, N, group int) {
	var ws Workspace
	matmulBTW4A8Into(&ws, a, w4, wScales, dst, M, K, N, group)
}

// matmulBTW4A8Into is matmulBTW4A8 with caller-supplied scratch (a Workspace), so
// a steady-state int4 decode loop allocates nothing: the activation is quantized
// once into the Workspace's reusable int8/f32 buffers instead of a fresh
// make([]int8, M*K) + make([]float32, M) per call — the same alloc matmulBTW8A8
// was re-engineered to remove, now available for the RAM-constrained int4 path.
// Output is bit-identical to matmulBTW4A8.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTW4A8Into(ws *Workspace, a []float32, w4 []byte, wScales []float32, dst []float32, M, K, N, group int) {
	// Always-on O(1) entry guard (M2): the aikit_checks contract below compiles
	// to a no-op in production, so without this a bad shape would fault inside a
	// worker goroutine (uncatchable). This panics recoverably, caller-side.
	checkMatmulW4A8("matmulBTW4A8", len(a), len(w4), len(wScales), len(dst), M, K, N, group)
	checkGroupMatmul("matmulBTW4A8", len(a), w4, wScales, len(dst), M, K, N, group)
	if g := actGroupFor(ws); g > 0 {
		matmulW4A8Grouped(ws, g, a, int4Layout{w4: w4, wS: wScales, group: group, K: K}, dst, M, N) // actgroup.go
		return
	}
	nGroups, bpr := groupsFor(K, group)
	aq := ws.int8Buf(M * K)
	aScales := ws.f32Buf(M)
	quantizeRowsInto(aq, aScales, a, M, K, ws.width)
	// Serial fast-path calls the named span directly (no closure → no heap
	// escape → zero alloc, the steady-state decode case). Only the parallel
	// branch pays a closure allocation. Mirrors matmulBTW8A8Into.
	if M*N*K < ws.thr() || N < 2 {
		w4a8Span(aq, aScales, w4, wScales, dst, M, K, N, group, nGroups, bpr, 0, N)
		return
	}
	ws.parallel(N, func(j0, j1 int) {
		w4a8Span(aq, aScales, w4, wScales, dst, M, K, N, group, nGroups, bpr, j0, j1)
	})
}

// w4a8Span computes output columns [j0,j1) for every row: dst[i,j] =
// (Σ_g scale[g]·(aq_i·w4_j)_g) · aScale_i, with a zero-activation-row shortcut.
func w4a8Span(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1 int) {
	// S-01's amd64 half (docs/task-simd-audit.md): at M>=4 a tile takes the first
	// 4-row blocks of activations over this whole column span, sharing each weight
	// row's nibble unpack across four rows instead of repeating it per row. Where
	// no tile applies — every non-amd64 target, M<4, a non-AVX2 core — w4a8TileRows
	// returns 0 and the call below is the whole span, byte-for-byte the code that
	// shipped before.
	mTiled := w4a8TileRows(aq, aScales, w4, wScales, dst, M, K, N, group, nGroups, bpr, j0, j1)
	if mTiled < M {
		w4a8SpanRows(aq, aScales, w4, wScales, dst, K, N, group, nGroups, bpr, mTiled, M, j0, j1)
	}
}

// w4a8SpanRows is w4a8Span's kernel over an explicit row range as well as a
// column range. Column-outer and row-inner, walking each weight row once per
// column — a factoring of the original loop, not a rewrite, so the tile's leftover
// activation rows run exactly the code the whole span used to run.
func w4a8SpanRows(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, K, N, group, nGroups, bpr, i0, i1, j0, j1 int) {
	// Same empty-row-range guard as w8a8SpanRows. This path has no caller that
	// can hit it today, which is precisely why it is worth pinning now.
	if i0 >= i1 {
		return
	}
	for j := j0; j < j1; j++ {
		prow := w4[j*bpr : j*bpr+bpr]
		srow := wScales[j*nGroups : j*nGroups+nGroups]
		for i := i0; i < i1; i++ {
			if aScales[i] == 0 {
				dst[i*N+j] = 0
				continue
			}
			dst[i*N+j] = dotW4A8(aq[i*K:i*K+K], prow, srow, group, K) * aScales[i]
		}
	}
}

// w4a8Op is one weight matrix in a batched W4A8 matmul. W4 is the [N,K] packed
// int4 weights in QuantizeGroupsInt4's layout (used in place — NOT copied),
// Scales the per-group f32 scales, Dst the [M,N] output, N the column count.
//
// Row4/Row4Scales are OPTIONAL and are the reason this struct is not simply
// w8a8Op with different field names. On arm64 an int4 tensor that has been
// through RepackInt4Row4 or WrapInt4(LayoutRow4) runs the split-half 4-row kernel, which
// measures ~42 GB/s against the canonical kernel's ~24. A batch form that
// accepted only the canonical layout would hand a row4-resident caller a 1.75×
// KERNEL regression in exchange for a ~1.26× fan-out gain — a net loss, and
// precisely for the decode path this exists to speed up. Supply them when the
// tensor has them and the batch keeps using them; leave them nil and the op runs
// canonical. W4/Scales are required either way, because a column sub-range that
// is not quad-aligned falls back to them (the two layouts are bit-identical, so
// the fallback is a dispatch detail, not a numeric one).
//
// SplitHalf is amd64's twin of Row4, at M=1 only (the batch path has no
// register-blocked tile for split-half, unlike WeightMat.MatmulBTW4A8Into's
// M>1 case — audit M-22 follow-up). UNLIKE row4, split-half does not
// interleave rows, so there is no quad-alignment carve-out: a SplitHalf op
// serves its ENTIRE requested column range directly, whole or not at all.
// It has no Scales twin of its own — split-half permutes nibbles within a
// group and never repacks scales (repackW4A8SplitHalf's own doc), so Scales
// serves double duty: canonical's per-group scales when W4 != nil, or the
// same shared per-group scales when only SplitHalf is set.
type w4a8Op struct {
	W4         []byte
	Scales     []float32
	Row4       []byte
	Row4Scales []float32
	SplitHalf  []byte
	Dst        []float32
	N          int
	// ScalesF16 / Row4ScalesF16 are Scales / Row4Scales as binary16 (a WeightMat's storage, Int4F16 /
	// Int4Row4F16). Where set they are used instead of the f32 field, and the f32 field may be nil.
	ScalesF16     []uint16
	Row4ScalesF16 []uint16
}

func (op *w4a8Op) scalesLen() int {
	if op.ScalesF16 != nil {
		return len(op.ScalesF16)
	}
	return len(op.Scales)
}

func (op *w4a8Op) row4ScalesLen() int {
	if op.Row4ScalesF16 != nil {
		return len(op.Row4ScalesF16)
	}
	return len(op.Row4Scales)
}

// matmulBTW4A8Batch runs several W4A8 matmuls that share the SAME activation
// a[M,K] — fused q/k/v or gate/up — in ONE parallel region: the activation is
// quantized once and the goroutine fork/join is amortized across every op's
// columns (the concatenated [0, ΣN) column space is split across workers),
// instead of one quantize + one fork/join per matmul. The weights stay in place,
// so a caller that aliases int4 weights zero-copy gets the dispatch reduction
// with no concat copy. Mirrors matmulBTW8A8Batch.
//
// group is one scalar for the whole batch, matching matmulBTW4A8Into's own
// signature: q/k/v share a group size within a layer, and so do gate/up.
//
// WHY THIS EXISTS, measured before it was written (docs/task-simd-audit.md
// S-02's "measure first"). Per-shard timestamps across one fan-out show a START
// spread of 92.6 µs against a median shard duration of 57.7 µs, with durations
// uniform to 1.07× — goroutine-wake stagger, not P/E-core shard skew. Putting
// more work under one barrier therefore amortizes the stagger, and it does:
// 1 matrix per barrier 58.8 GB/s, 2 (gate‖up) 68.8, 3 (q‖k‖v) 74.0, 8 87.4, at
// six workers. The control that makes those numbers mean something is the
// single-worker row, which is FLAT at ~25 GB/s across the same sweep — with one
// worker there is no stagger to amortize, so the effect is the barrier and not
// cache residency.
//
// Numerically identical to calling matmulBTW4A8Into once per op.
//
// Output contract: overwrites each op's Dst; do not pre-zero. Covers Dst[:M*op.N] of every op.
func matmulBTW4A8Batch(ws *Workspace, a []float32, M, K, group int, ops []w4a8Op) {
	if len(ops) == 0 {
		return
	}
	// Validate every op BEFORE the fan-out: the span indexes op slices inside
	// ws.parallel goroutines, where an out-of-range access is an unrecoverable
	// panic. Checking here makes it recoverable and caller-side, exactly as the
	// non-batch path does.
	totalN := 0
	for _, op := range ops {
		// audit M-22: a repacked-only op (W4 nil) has no canonical bytes to
		// validate — check Row4/Row4Scales's (or SplitHalf's) length against
		// the SAME formula instead. RepackW4A8Row4's own contract ("same byte
		// count as the input; only the bit arrangement changes") is what
		// makes this valid for row4; split-half shares Scales with canonical
		// (never repacked), so its own length check reuses Scales directly. A
		// canonical op (W4 != nil) is checked exactly as before either case
		// existed.
		w4Len, scalesLen := len(op.W4), op.scalesLen()
		checkPacked, checkScales := op.W4, op.Scales
		switch {
		case op.W4 != nil:
			// unchanged.
		case op.Row4 != nil:
			w4Len, scalesLen = len(op.Row4), op.row4ScalesLen()
			checkPacked, checkScales = op.Row4, op.Row4Scales
		case op.SplitHalf != nil:
			w4Len, scalesLen = len(op.SplitHalf), op.scalesLen()
			checkPacked, checkScales = op.SplitHalf, op.Scales
		}
		checkMatmulW4A8("MatmulBTBatchInto", len(a), w4Len, scalesLen, len(op.Dst), M, K, op.N, group)
		if op.ScalesF16 == nil && op.Row4ScalesF16 == nil {
			checkGroupMatmul("MatmulBTBatchInto", len(a), checkPacked, checkScales, len(op.Dst), M, K, op.N, group)
		}
		totalN += op.N
	}
	if g := actGroupFor(ws); g > 0 {
		// One quantization for the batch (R-14): each op used to quantize a again inside matmulW4A8Grouped. The
		// block is the workspace's own (batchQ), apart from the scratch the kernels draw on, and every op's kernel
		// reads only it, so each op's output is the bits its own quantizing call gave.
		QuantizeActQ(a, M, K, g, &ws.batchQ)
		for _, op := range ops {
			l := int4Layout{w4: op.W4, sh: op.SplitHalf, r4: op.Row4, wS: op.Scales, r4S: op.Row4Scales, group: group, K: K}
			if op.ScalesF16 != nil {
				l.wS, l.wS16 = nil, op.ScalesF16
			}
			if op.Row4ScalesF16 != nil {
				l.r4S, l.r4S16 = nil, op.Row4ScalesF16
			}
			matmulW4A8GroupedQ(ws, &ws.batchQ, l, op.Dst, M, op.N) // actgroup.go
		}
		return
	}
	nGroups, bpr := groupsFor(K, group)
	aq := ws.int8Buf(M * K)
	aScales := ws.f32Buf(M)
	quantizeRowsInto(aq, aScales, a, M, K, ws.width)
	corr := w4a8BatchCorr(ws, aq, M, K, group, nGroups, ops)
	if M*totalN*K < ws.thr() || totalN < 2 {
		w4a8BatchSpan(aq, corr, aScales, ops, M, K, group, nGroups, bpr, 0, totalN)
		return
	}
	ws.parallel(totalN, func(g0, g1 int) {
		w4a8BatchSpan(aq, corr, aScales, ops, M, K, group, nGroups, bpr, g0, g1)
	})
}

// w4a8BatchSpan computes the [g0,g1) slice of the ops' concatenated column
// space, mapping each global column back to its op and local column. Named (not
// a closure) so the serial caller pays no allocation.
//
// Each op's slice is handed to w4a8Span unchanged, which is what keeps this
// bit-identical for free and keeps amd64's M>=4 row tiling (w4a8TileRows, called
// inside w4a8Span) working on the batched shape rather than being bypassed.
func w4a8BatchSpan(aq []int8, corr []int32, aScales []float32, ops []w4a8Op, M, K, group, nGroups, bpr, g0, g1 int) {
	base := 0
	for _, op := range ops {
		lo, hi := max(g0, base), min(g1, base+op.N)
		if lo < hi {
			w4a8BatchOp(aq, corr, aScales, op, M, K, group, nGroups, bpr, lo-base, hi-base)
		}
		base += op.N
	}
}

// w4a8BatchOp computes one op's local column range [j0,j1), preferring the row4
// kernel over the quad-aligned interior when the op carries that layout, or the
// split-half kernel over the WHOLE range when it carries that one instead (audit
// M-22 follow-up: split-half has no row-interleave, so unlike row4 it has no
// quad-alignment carve-out — a SplitHalf op serves its entire requested range or
// none of it).
//
// The edges are the only fiddly part for row4, and they are rarely non-empty: fan-out
// shard boundaries are multiples of 8 columns and real N values are multiples of
// 4, so the interior usually covers everything. When it does not, the unaligned
// columns run canonical — legitimate because the two layouts are bit-identical
// for the same logical weights, which is what TestDotW4A8SplitHalf4Row_bitIdenticalToCanonical
// pins, so this is a dispatch choice and never a numeric one.
//
// op.W4 == nil (a repacked-only WeightMat's op, audit M-22) reaches canonical
// only for an edge (row4) or at M>1 (row4 or split-half) — this batched path has
// no register-blocked tile for EITHER repacked layout (unlike
// WeightMat.MatmulBTW4A8Into's M>1 case, which has both: row4's on arm64,
// split-half's on amd64 as of this follow-up), so M>1 was already canonical-only
// for a repacked-only op before and after that method-level fix. A batch where
// every op shares N%4==0 keeps every row4 edge empty (ws.parallel's fan-out
// shards on multiples of 8, and a 4-aligned base plus an 8-aligned shard boundary
// is 4-aligned), so this is the narrow, mixed-shape case: PANIC rather than pass
// nil into w4a8Span's length checks three calls down, naming what a repacked-only
// tensor cannot do here instead of an unattributed nil-slice fault.
func w4a8BatchOp(aq []int8, corr []int32, aScales []float32, op w4a8Op, M, K, group, nGroups, bpr, j0, j1 int) {
	canonical := func(c0, c1 int) {
		if c0 >= c1 {
			return
		}
		if op.W4 == nil {
			panic(fmt.Sprintf("linalg: w4a8BatchOp: repacked-only op (N=%d) needs the canonical "+
				"fallback for columns [%d,%d) at M=%d — the fused int4 batch serves split-half "+
				"at M=1 only and row4 on whole-quad boundaries; a repacked-only WeightMat "+
				"cannot be used in a batch whose shard boundaries split one of its row4 quads, or "+
				"(for split-half) at M>1", op.N, c0, c1, M))
		}
		if op.ScalesF16 != nil {
			w4a8SpanF16(aq, aScales, op.W4, op.ScalesF16, op.Dst, M, K, op.N, group, nGroups, bpr, c0, c1)
			return
		}
		w4a8Span(aq, aScales, op.W4, op.Scales, op.Dst, M, K, op.N, group, nGroups, bpr, c0, c1)
	}
	if op.SplitHalf != nil && splitHalfUsable() && M == 1 && group == 32 && K%group == 0 {
		if op.ScalesF16 != nil {
			w4a8BatchSplitHalfSpanF16(aq, aScales[0], op.SplitHalf, op.ScalesF16, op.Dst, K, op.N, nGroups, bpr, j0, j1)
			return
		}
		w4a8BatchSplitHalfSpan(aq, aScales[0], op.SplitHalf, op.Scales, op.Dst, K, op.N, nGroups, bpr, j0, j1)
		return
	}
	if op.Row4 == nil || !row4Usable() || group != 32 || op.N%4 != 0 || K%group != 0 || K < group {
		canonical(j0, j1)
		return
	}
	q0, q1 := (j0+3)/4, j1/4 // the quad-aligned interior of [j0,j1)
	if q0 >= q1 {
		canonical(j0, j1)
		return
	}
	canonical(j0, q0*4)
	if M == 1 {
		if aScales[0] == 0 {
			clear(op.Dst[q0*4 : q1*4])
		} else if op.Row4ScalesF16 != nil {
			w4a8BatchRow4SpanF16(aq[:K], corr, aScales[0], op.Row4, op.Row4ScalesF16, op.Dst, nGroups, bpr, q0, q1)
		} else {
			w4a8BatchRow4Span(aq[:K], corr, aScales[0], op.Row4, op.Row4Scales, op.Dst, nGroups, bpr, q0, q1)
		}
	} else if op.Row4ScalesF16 != nil {
		w4a8BatchRow4TileSpanF16(aq, aScales, op.Row4, op.Row4ScalesF16, op.Dst, M, K, op.N, nGroups, bpr, q0, q1)
	} else {
		w4a8BatchRow4TileSpan(aq, aScales, op.Row4, op.Row4Scales, op.Dst, M, K, op.N, nGroups, bpr, q0, q1)
	}
	canonical(q1*4, j1)
}

// matmulBTQ4 computes dst[M,N] = a[M,K] · bᵀ where b is the [N,K] matrix stored
// as group-wise int4 (bPacked nibbles + bScales per group; see
// QuantizeGroupsInt4). Each weight row is dequantized ONCE into a full K-wide
// f32 scratch (4-bit code − 8, times its group scale — the same per-element
// reconstruction as DequantizeRowInt4), then the SIMD dotF32 kernel (AVX2/NEON,
// the primitive MatmulBT uses) runs over the WHOLE row. So the dequant is the
// only scalar work (O(K), like the int8-widen in matmulBTQ8) and the
// multiply-accumulate is one vectorized pass — not K/group tiny 32-wide dots,
// which were so per-call-overhead-bound they ran slower than scalar.
//
// Column-outer: each weight row's dequant is reused across the M activation
// rows (prefill / speculative verify), streaming the weight once. Activations
// stay f32. The scratch is K wide, allocated once per worker.
//
// Output matches DequantizeRowInt4-then-MatmulBT bit-for-bit (the same order the
// Q4 parity test references); the prior per-group-dot kernel only matched within
// tolerance, so this is also slightly MORE faithful, not less.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTQ4(a []float32, bPacked []byte, bScales []float32, dst []float32, M, K, N, group int) {
	var ws Workspace
	matmulBTQ4Into(&ws, a, bPacked, bScales, dst, M, K, N, group)
}

// matmulBTQ4Into is matmulBTQ4 through a Workspace — same win as matmulBTQ8Into:
// the serial path takes its dequantized-weight-row scratch from ws.deqBuf(K)
// (zero alloc after warm-up), the parallel path keeps a per-worker scratch. Output
// is byte-identical (audit #14).
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:M*N].
func matmulBTQ4Into(ws *Workspace, a []float32, bPacked []byte, bScales []float32, dst []float32, M, K, N, group int) {
	// Always-on entry guard (M2); checkGroupMatmul below is a no-op without
	// -tags aikit_checks. Same group-int4 shape contract as matmulBTW4A8.
	checkMatmulW4A8("matmulBTQ4", len(a), len(bPacked), len(bScales), len(dst), M, K, N, group)
	checkGroupMatmul("matmulBTQ4", len(a), bPacked, bScales, len(dst), M, K, N, group)
	nGroups, bpr := groupsFor(K, group)
	if M*N*K < ws.thr() || N < 2 {
		q4Span(a, bPacked, bScales, dst, M, K, N, group, nGroups, bpr, 0, N, ws.deqBuf(K))
		return
	}
	ws.parallel(N, func(j0, j1 int) {
		q4Span(a, bPacked, bScales, dst, M, K, N, group, nGroups, bpr, j0, j1, make([]float32, K))
	})
}

func q4Span(a []float32, bPacked []byte, bScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1 int, deq []float32) {
	for j := j0; j < j1; j++ {
		DequantizeRowInt4(bPacked[j*bpr:j*bpr+bpr], bScales[j*nGroups:j*nGroups+nGroups], group, K, deq)
		for i := range M {
			dst[i*N+j] = dotF32(a[i*K:i*K+K], deq)
		}
	}
}
