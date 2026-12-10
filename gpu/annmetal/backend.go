//go:build darwin

// Package annmetal is the native-Metal ann.Backend — int8 corpus GEMV and GEMM plus
// on-device top-k on Apple GPUs, the seam ann.FlatI8.EnableGPU() plugs into.
package annmetal

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"unsafe"

	gpu "github.com/townsendmerino/aikit/gpu"
	"github.com/townsendmerino/aikit/v2/ann"
)

// annbackend.go registers a native-Metal implementation of ann.Backend, so an
// ann.FlatI8 that calls EnableGPU scores its int8 corpus GEMV on the GPU. This is
// the Phase-1 "one proving consumer": it exercises the whole device path — the
// lifted device layer + a minimal W8A8 GEMV kernel — on aikit's highest-fit
// workload (queries × the whole index), parity-gated against the CPU
// linalg.MatmulBTW8A8 (gemv_test.go). The kernels here are intentionally minimal
// and correctness-only; the tuned decode kernel is Phase 1b/2.
//
// Two kernels: gemv_w8a8 scores ONE query against the whole index (FlatI8.Query),
// gemm_w8a8_tiled scores M queries in one dispatch (FlatI8.QueryBatch) — the batched
// int8 GEMM that is the GPU's sweet spot (Phase 2). Both compute the exact int32 dot
// of the host-quantized int8 query against each row, then the query/row rescale — the
// same value w8a8Span produces on the CPU, so GPU and CPU rank identically.
//
// gemm_w8a8_tiled stages a TILE×TILE block of the query tile (A) and the corpus tile (B)
// through threadgroup memory per K-chunk, so each int8 code is read from global memory
// ONCE per tile rather than once per output — the same tiling that took the f32 GEMM from
// ~350 to ~1080 GFLOP/s. It stays BIT-IDENTICAL to the naive one-thread-per-output kernel
// it replaced: the accumulator is int32 and integer addition is associative, so chunking
// K cannot change the sum (a much sharper property than a tolerance, and the batch parity
// test asserts it). Launch with dispatchThreadgroups over a 2-D (ceil(N/TILE), ceil(M/TILE))
// grid of TILE×TILE threads. The first Apple ANN slice showed the naive kernel (~8 GOP/s)
// LOSING ~5× to the SIMD CPU (docs/BENCH-gpu-results.md); this is the Phase-2 fix.
const w8a8Src = `
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
#define TILE 16
// gemv_w8a8 scores ONE query against every row: one SIMD-GROUP per output row, not one
// thread. The naive one-thread-per-row form (lanes j and j+1 read addresses K bytes apart)
// touched 32 cache lines per warp and used one byte from each — measured 4.7% of the M1 Pro's
// 182 GB/s streaming ceiling, and LOST to the CPU SIMD path. Here the 32 lanes of a SIMD-group
// walk the SAME row: lane L reads the L-th char4 chunk, striding by the group width, so the 32
// lanes cover a contiguous 128-byte span (fully-used cache lines / coalesced). simd_sum folds
// the lanes' int32 partials — exact, not approximate, because integer addition is associative
// (this kernel is bit-identity-exempt for that reason; the f32 kernels are NOT).
//
// Launch is N × threadExecutionWidth threads with the threadgroup a multiple of the width, so
// j = gid/W is the row (0..N-1 exactly — Metal's dispatchThreads launches EXACTLY that many,
// no round-up) and lane = gid%W is the SIMD lane; no bound check is needed because every
// thread maps to a valid row. W is read from the hardware, not assumed 32.
kernel void gemv_w8a8(
    device const char*  codes  [[buffer(0)]],   // [N*K] int8, row-major
    device const char*  qi8    [[buffer(1)]],   // [K]   int8 query (host-quantized)
    device const float* scales [[buffer(2)]],   // [N]   per-row scale
    constant uint&      K      [[buffer(3)]],
    constant float&     qscale [[buffer(4)]],   // query scale (0 ⇒ all-zero query)
    device float*       out    [[buffer(5)]],   // [N]   scores
    uint gid [[thread_position_in_grid]],
    uint W   [[threads_per_simdgroup]]) {
    uint j    = gid / W;                 // output row this SIMD-group owns
    uint lane = gid % W;                 // == thread_index_in_simdgroup (tg is a multiple of W)
    device const char* row = codes + (ulong)j * K;
    int acc = 0;
    if ((K & 3u) == 0u) {
        // Coalesced char4 path (K%4==0 ⇒ row and qi8 are 4-byte aligned): no __dp4a on Metal,
        // so load char4 per lane and do the four products explicitly.
        device const char4* r4 = (device const char4*)row;
        device const char4* q4 = (device const char4*)qi8;
        for (uint c = lane; c < (K >> 2); c += W) {
            char4 a = q4[c], b = r4[c];
            acc += int(a.x)*int(b.x) + int(a.y)*int(b.y) + int(a.z)*int(b.z) + int(a.w)*int(b.w);
        }
    } else {
        // K not a multiple of 4: scalar strided fallback (still lane-coalesced byte reads).
        for (uint k = lane; k < K; k += W) acc += int(qi8[k]) * int(row[k]);
    }
    int total = simd_sum(acc);           // fold the W lane partials (int add is associative)
    if (lane == 0) out[j] = float(total) * qscale * scales[j];
}
// gemm_w8a8_qtile — the batched GEMM for the shape ANN actually has (audit M-16).
//
// gemm_w8a8_tiled below is the 16x16 byte-tiled form: one output per thread,
// byte-granular threadgroup staging. That is the same shape CUDA's sweep ranked
// WORST and that the roofline campaign measured at ~3% of either M1 Pro roof —
// and the July dead end that concluded "GPU loses ~5x to the SIMD CPU" measured
// that kernel, not the one CUDA's sweep found best. So the dead end's premise is
// what is being retested here, not its arithmetic.
//
// The shape is skinny-M: a handful of QUERIES against a huge corpus. A 64x64
// output tile is the wrong geometry for that — at M=8 it wastes seven eighths of
// every tile. What batching should buy is reading each corpus row ONCE and
// amortizing it across the queries, and that is exactly what this does, reusing
// the structure gemv_w8a8 above already proved: one SIMD-GROUP per corpus row,
// its 32 lanes walking the row in char4 chunks so each warp covers a contiguous
// 128-byte span, and simd_sum folding the lane partials at the end.
//
// The difference from gemv is QTILE accumulators instead of one: a lane loads the
// corpus chunk once and MACs it against QTILE query chunks. The corpus is the
// streamed operand (N*K bytes); the queries are tiny and stay in cache. So the
// corpus traffic per output falls by QTILE.
//
// BIT-IDENTICAL to gemm_w8a8_tiled and to the CPU: the accumulator is int32 and
// integer addition is associative, so neither the lane split nor the simd_sum
// tree can change the sum, and the epilogue applies the same
// qscale[m]*scales[j] in the same order.
#define QTILE 8
kernel void gemm_w8a8_qtile(
    device const char*  codes  [[buffer(0)]],   // [N*K] int8 corpus rows
    device const char*  qi8    [[buffer(1)]],   // [M*K] int8 queries
    device const float* scales [[buffer(2)]],   // [N]
    constant uint&      K      [[buffer(3)]],
    constant uint&      N      [[buffer(4)]],
    device const float* qscale [[buffer(5)]],   // [M]
    device float*       out    [[buffer(6)]],   // [M*N] scores, row-major
    constant uint&      M      [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint W   [[threads_per_simdgroup]]) {
    uint group = gid / W;
    uint lane  = gid % W;
    uint j     = group % N;            // corpus row this SIMD-group owns
    uint mBase = (group / N) * QTILE;  // this pass's query block
    if (j >= N || mBase >= M) return;

    device const char* row = codes + (ulong)j * K;
    int acc[QTILE];
    for (uint t = 0; t < QTILE; t++) acc[t] = 0;

    if ((K & 3u) == 0u) {
        device const char4* r4 = (device const char4*)row;
        for (uint c = lane; c < (K >> 2); c += W) {
            char4 b = r4[c];           // read the corpus chunk ONCE for all QTILE queries
            for (uint t = 0; t < QTILE; t++) {
                // Clamp rather than branch: a past-the-end query recomputes the
                // last row's product and its store is skipped below, which keeps
                // the loop bound a compile-time QTILE so acc[] stays in registers.
                uint m = mBase + t; if (m >= M) m = M - 1;
                char4 a = ((device const char4*)(qi8 + (ulong)m * K))[c];
                acc[t] += int(a.x)*int(b.x) + int(a.y)*int(b.y) + int(a.z)*int(b.z) + int(a.w)*int(b.w);
            }
        }
    } else {
        for (uint k = lane; k < K; k += W) {
            int b = int(row[k]);
            for (uint t = 0; t < QTILE; t++) {
                uint m = mBase + t; if (m >= M) m = M - 1;
                acc[t] += int(qi8[(ulong)m * K + k]) * b;
            }
        }
    }
    for (uint t = 0; t < QTILE; t++) {
        int total = simd_sum(acc[t]);
        uint m = mBase + t;
        if (lane == 0 && m < M) out[(ulong)m * N + j] = float(total) * qscale[m] * scales[j];
    }
}
kernel void gemm_w8a8_tiled(
    device const char*  codes  [[buffer(0)]],   // [N*K] int8 (corpus rows = B)
    device const char*  qi8    [[buffer(1)]],   // [M*K] int8 queries (= A)
    device const float* scales [[buffer(2)]],   // [N]
    constant uint&      K      [[buffer(3)]],
    constant uint&      N      [[buffer(4)]],
    device const float* qscale [[buffer(5)]],   // [M] per-query scale
    device float*       out    [[buffer(6)]],   // [M*N] scores, row-major
    constant uint&      M      [[buffer(7)]],
    uint2 tgpos [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup char As[TILE][TILE]; // query tile  [m-local][k]
    threadgroup char Bs[TILE][TILE]; // corpus tile [n-local][k]
    int tx = (int)tid.x, ty = (int)tid.y;
    int m = (int)tgpos.y * TILE + ty;    // query row
    int n = (int)tgpos.x * TILE + tx;    // corpus row (output column)
    int bRow = (int)tgpos.x * TILE + ty; // the corpus row this thread STAGES (not the one it uses)
    int acc = 0;
    for (uint k0 = 0; k0 < K; k0 += TILE) {
        uint k = k0 + (uint)tx;
        As[ty][tx] = (m < (int)M && k < K) ? qi8[(ulong)m * K + k] : (char)0;
        Bs[ty][tx] = (bRow < (int)N && k < K) ? codes[(ulong)bRow * K + k] : (char)0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < TILE; kk++) acc += int(As[ty][kk]) * int(Bs[tx][kk]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < (int)M && n < (int)N) out[(ulong)m * N + (ulong)n] = float(acc) * qscale[m] * scales[n];
}
// topk_rows selects each query's top-k directly on the device, so QueryBatch never copies
// (or allocates on the host) the full M*N score matrix — only M*k hits cross back. One
// threadgroup per query, TOPK_TG threads: each thread strip-scans the row keeping a local
// top-k and sorts it, then the TOPK_TG partial lists are folded by a PARALLEL TREE MERGE
// (log2(TOPK_TG) steps, each an O(k) two-list merge) leaving the group's top-k in slot 0.
// The prior form had thread 0 merge all TOPK_TG*k candidates alone while the rest idled; it
// measured at 1.5–8% of streaming bandwidth (docs/internal/roofline-2026-08.md §6). The order
// is (score DESC, index ASC) — byte-for-byte FlatI8.topHits's tie-break — so the device top-k
// is the SAME set the CPU picks, independent of merge strategy. k is capped at TOPK_MAXK (else
// QueryBatch falls back). TOPK_TG must be a power of two (the reduction halves the stride) and
// the dispatch launches exactly TOPK_TG threads per group, so every group is full.
#define TOPK_TG   128
#define TOPK_MAXK 16
// tkBetter: is (sa,ia) strictly ahead of (sb,ib) in topHits order — score desc, then index
// asc? Filler slots carry (-INF, -1), so any real entry outranks them.
static inline bool tkBetter(float sa, int ia, float sb, int ib) {
    return sa > sb || (sa == sb && ia < ib);
}
kernel void topk_rows(
    device const float* scores   [[buffer(0)]], // [M*N]
    constant uint&      N        [[buffer(1)]],
    constant uint&      k        [[buffer(2)]],
    device int*         outIdx   [[buffer(3)]], // [M*k]
    device float*       outScore [[buffer(4)]], // [M*k]
    uint m [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]]) {
    threadgroup float mScore[TOPK_TG * TOPK_MAXK];
    threadgroup int   mIdx  [TOPK_TG * TOPK_MAXK];
    device const float* row = scores + (ulong)m * N;
    // 1. strip-scan: this thread's local top-k over its stride of the row (unsorted, worst-tracked).
    float ls[TOPK_MAXK];
    int   li[TOPK_MAXK];
    // worstS/worstI mirror ls[worst]/li[worst] in scalars so the common case — an element that
    // does not beat the current worst — is a register-only compare that never touches the
    // dynamically-indexed (i.e. local-memory-backed) ls/li arrays. Those are read only on an
    // actual eviction, ~k·ln(N/k) times over the strip rather than once per element.
    int cnt = 0, worst = 0;
    float worstS = INFINITY;
    int   worstI = 0;
    for (uint j = tid; j < N; j += tgsz) {
        float s = row[j]; int idx = (int)j;
        if (cnt < (int)k) {
            ls[cnt] = s; li[cnt] = idx; cnt++;
            if (cnt == (int)k) {
                worst = 0;
                for (int t = 1; t < (int)k; t++)
                    if (tkBetter(ls[worst], li[worst], ls[t], li[t])) worst = t;
                worstS = ls[worst]; worstI = li[worst];
            }
        } else if (tkBetter(s, idx, worstS, worstI)) {
            ls[worst] = s; li[worst] = idx;
            worst = 0;
            for (int t = 1; t < (int)k; t++)
                if (tkBetter(ls[worst], li[worst], ls[t], li[t])) worst = t;
            worstS = ls[worst]; worstI = li[worst];
        }
    }
    for (int t = cnt; t < (int)k; t++) { ls[t] = -INFINITY; li[t] = -1; }
    // 2. sort this thread's k entries into topHits order (selection sort, k ≤ TOPK_MAXK).
    for (int a = 0; a < (int)k; a++) {
        int best = a;
        for (int b = a + 1; b < (int)k; b++)
            if (tkBetter(ls[b], li[b], ls[best], li[best])) best = b;
        float ts = ls[a]; ls[a] = ls[best]; ls[best] = ts;
        int   ti = li[a]; li[a] = li[best]; li[best] = ti;
    }
    for (int t = 0; t < (int)k; t++) { mScore[tid * (int)k + t] = ls[t]; mIdx[tid * (int)k + t] = li[t]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. parallel tree merge: fold tgsz sorted lists pairwise. Active thread tid merges its
    //    sorted-k list with tid+stride's, keeping the top-k of the two (linear two-pointer, O(k)).
    //    tid+stride is inactive this round, so its list is stable; A is written only after it is
    //    fully read. Leaves the group's top-k in slot 0.
    for (uint stride = tgsz >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            threadgroup float* A  = &mScore[tid * (int)k];
            threadgroup int*   AI = &mIdx[tid * (int)k];
            threadgroup float* B  = &mScore[(tid + stride) * (int)k];
            threadgroup int*   BI = &mIdx[(tid + stride) * (int)k];
            float rs[TOPK_MAXK];
            int   ri[TOPK_MAXK];
            int ia = 0, ib = 0;
            for (int r = 0; r < (int)k; r++) {
                if (ib >= (int)k || (ia < (int)k && tkBetter(A[ia], AI[ia], B[ib], BI[ib]))) {
                    rs[r] = A[ia]; ri[r] = AI[ia]; ia++;
                } else {
                    rs[r] = B[ib]; ri[r] = BI[ib]; ib++;
                }
            }
            for (int r = 0; r < (int)k; r++) { A[r] = rs[r]; AI[r] = ri[r]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // 4. slot 0 holds the merged top-k already in topHits order.
    if (tid == 0)
        for (int r = 0; r < (int)k; r++) {
            outScore[(uint)m * k + (uint)r] = mScore[r];
            outIdx[(uint)m * k + (uint)r]   = mIdx[r];
        }
}`

type metalBackend struct {
	dev    *gpu.Device
	q      gpu.Queue
	gemv   gpu.Pipeline // one query  × N rows (FlatI8.Query), SIMD-group per row
	gemvW  int          // gemv's SIMD-group width (threadExecutionWidth); launch is N×this
	gemmqW int          // gemm_w8a8_qtile's SIMD-group width, same role
	gemm   gpu.Pipeline // M queries × N rows (FlatI8.QueryBatch), 16x16 byte-tiled (fallback)
	gemmq  gpu.Pipeline // M queries × N rows, SIMD-group-per-row QTILE form (audit M-16)
	topk   gpu.Pipeline // per-query top-k over the device score matrix
}

// topkTG / topkMaxK mirror the topk_rows kernel's TOPK_TG / TOPK_MAXK; k above topkMaxK
// falls back to the ScoreBatch (full-matrix) path.
//
// topkMinN is the corpus size below which on-device top-k is DECLINED (→ ScoreBatch + host
// top-k). Measured on M1 Pro (docs/BENCH-gpu-results.md): the second dispatch + the top-k
// reduction pass cost more than the M*N readback they save at small N (device top-k *lost* at
// N=1e4), but win at N≥1e5 — 1.29→1.73× / 1.25→1.98× at batch 64/256 — and win larger still as
// the M*N host allocation the ScoreBatch path makes (~1 GB at N=1e6, batch=256) becomes
// prohibitive. So it is a LARGE-N optimization, gated here rather than applied blindly.
const (
	topkTG   = 128
	topkMaxK = 16
	topkMinN = 100_000
)

// init reaches Metal and registers the backend. If there is no Metal GPU (or the
// kernel fails to compile), it registers nothing — ann.FlatI8 then stays on the
// CPU and EnableGPU returns "no backend". Building this package is the opt-in.
func init() {
	dev, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		return
	}
	lib, err := dev.CompileLibrary(w8a8Src, gpu.MSL3_1)
	if err != nil {
		dev.ReleaseObjects()
		return
	}
	gemv, err := dev.NewComputePipeline(lib, "gemv_w8a8")
	if err != nil {
		dev.ReleaseObjects()
		return
	}
	gemm, err := dev.NewComputePipeline(lib, "gemm_w8a8_tiled")
	if err != nil {
		dev.ReleaseObjects()
		return
	}
	gemmq, err := dev.NewComputePipeline(lib, "gemm_w8a8_qtile")
	if err != nil {
		dev.ReleaseObjects()
		return
	}
	topk, err := dev.NewComputePipeline(lib, "topk_rows")
	if err != nil {
		dev.ReleaseObjects()
		return
	}
	w := gemv.ThreadExecutionWidth()
	if w <= 0 {
		w = 32 // every Apple GPU is 32; guard a bad query rather than divide by zero on launch
	}
	wq := gemmq.ThreadExecutionWidth()
	if wq <= 0 {
		wq = 32
	}
	registered = &metalBackend{dev: dev, q: dev.NewCommandQueue(), gemv: gemv, gemvW: w, gemmqW: wq, gemm: gemm,
		gemmq: gemmq, topk: topk}
	ann.RegisterBackend(registered)
}

// registered is the backend init registered (nil without a Metal GPU); tests reach the device through it.
var registered *metalBackend

func (b *metalBackend) Name() string { return "metal" }

// runLocked runs a 1-D dispatch pinned to one OS thread. Run1D allocates and
// drains an NSAutoreleasePool, and objc requires the drain on the SAME thread as
// the alloc — but a Go goroutine can migrate between the two, draining on the
// wrong thread and crashing (an intermittent SIGSEGV). Pinning the thread across
// the whole dispatch keeps them together. (goinfer's decode avoids this with a
// dedicated LockOSThread executor; the per-call proving path locks here instead.)
func (b *metalBackend) runLocked(p gpu.Pipeline, n, tg int, bufs ...gpu.Buffer) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b.q.Run1D(p, n, tg, bufs...)
}

// qtileGEMM dispatches the batched score GEMM (audit M-16).
//
// The QTILE kernel is a 1-D dispatch of one SIMD-GROUP per (corpus row, query
// block): ceil(M/QTILE) blocks x N rows x W lanes. It replaces the 16x16
// byte-tiled 2-D dispatch, whose geometry wastes most of every tile at the
// skinny-M shape ANN actually runs and which measured ~3% of roof.
//
// Both kernels take the same buffers in the same order and produce identical
// bits (int32 accumulator, same epilogue), so this is a dispatch swap.
const qtileQ = 8 // must match QTILE in the MSL source

// THE GRID IS 32 BITS WIDE. The kernel reads its position as a uint and Metal keeps the low
// 32 bits of a wider dispatch without reporting anything, so a launch past maxGridThreads would
// leave most of the score matrix unwritten under a Completed command buffer. A batch too big
// for one launch therefore runs as several, each over a whole number of query blocks: the
// query, query-scale and score buffers are bound at the chunk's first query and mbuf carries
// the chunk's own M, so the kernel sees an ordinary smaller batch. qi8, qscale and scores must
// be bound at offset 0 on entry. newI8Index refuses an index whose single block does not fit
// (gridFits), so every chunk holds at least one block.
func (b *metalBackend) runGEMM(M, N, K int, codes, qi8, scales, kbuf, nbuf, qscale, scores, mbuf gpu.Buffer) {
	W := b.gemmqW
	tg := W * 8 // whole SIMD-groups per threadgroup
	step := maxGridThreads / (N * W) * qtileQ
	for m0 := 0; m0 < M; m0 += step {
		mc := min(M-m0, step)
		mbuf.SetU32(uint32(mc))
		blocks := (mc + qtileQ - 1) / qtileQ
		b.runLocked(b.gemmq, blocks*N*W, tg, codes, qi8.At(m0*K), scales, kbuf, nbuf, qscale.At(m0*4), scores.At(m0*N*4), mbuf)
	}
}

// maxGridThreads is the most threads one 1-D dispatch may launch: the kernels index the grid
// with a 32-bit thread_position_in_grid. A variable so a test can lower it and exercise the
// chunked launch without a multi-gigabyte score matrix.
var maxGridThreads = math.MaxUint32

// gridFits reports whether n rows can be scored at all: the single-query GEMV launches
// n × gemvW threads and one query block of the batched GEMM n × gemmqW, each in one dispatch.
func (b *metalBackend) gridFits(n int) bool {
	return n <= maxGridThreads/max(b.gemvW, b.gemmqW)
}

// runLocked2D is runLocked for a 2-D dispatchThreadgroups grid — the tiled GEMM's shape
// (gx×gy whole threadgroups of tgx×tgy threads), same OS-thread pinning for the autorelease
// pool.
func (b *metalBackend) runLocked2D(p gpu.Pipeline, gx, gy, tgx, tgy int, bufs ...gpu.Buffer) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	b.q.Run2D(p, gx, gy, tgx, tgy, bufs...)
}

// NewI8Index uploads the int8 codes + scales resident on the device and allocates
// the reusable per-query scratch (quantized query, query scale, output).
func (b *metalBackend) NewI8Index(bq []int8, scales []float32, n, dim int) (idx ann.I8Index, err error) {
	return b.newI8Index(nil, bq, scales, n, dim)
}

// NewI8IndexMapped is NewI8Index without the copy of the codes (ann.MappedBackend): on unified memory the GPU reads
// them from the read-only file mapping they are a view into, through one no-copy buffer over the mapping's pages
// bound at the codes' offset. So a mapped index is not stored twice (memory campaign item 10). It declines — and
// EnableGPU copies instead — when the mapping's start is not page-aligned, the codes lie outside it, or their offset
// is not 4-byte aligned for binding.
func (b *metalBackend) NewI8IndexMapped(mapping []byte, bq []int8, scales []float32, n, dim int) (ann.I8Index, error) {
	if len(mapping) == 0 || len(bq) == 0 {
		return nil, fmt.Errorf("gpu: nothing to map")
	}
	page := uintptr(os.Getpagesize())
	base := uintptr(unsafe.Pointer(&mapping[0]))
	at := uintptr(unsafe.Pointer(&bq[0]))
	switch {
	case base%page != 0:
		return nil, fmt.Errorf("gpu: mapping is not page-aligned")
	case at < base || at+uintptr(len(bq)) > base+uintptr(len(mapping)):
		return nil, fmt.Errorf("gpu: codes are not inside the mapping")
	case (at-base)%4 != 0:
		return nil, fmt.Errorf("gpu: codes offset %d is not 4-byte aligned", at-base)
	}
	return b.newI8Index(&mappedCodes{mapping: mapping, offset: int(at - base)}, bq, scales, n, dim)
}

// mappedCodes is where a mapped index's codes are: offset bytes into mapping.
type mappedCodes struct {
	mapping []byte
	offset  int
}

func (b *metalBackend) newI8Index(m *mappedCodes, bq []int8, scales []float32, n, dim int) (idx ann.I8Index, err error) {
	if n <= 0 || dim <= 0 {
		return nil, fmt.Errorf("gpu: empty int8 index (n=%d dim=%d)", n, dim)
	}
	if len(bq) != n*dim || len(scales) != n {
		return nil, fmt.Errorf("gpu: int8 index shape mismatch (bq %d, scales %d, n=%d dim=%d)", len(bq), len(scales), n, dim)
	}
	if !b.gridFits(n) {
		return nil, fmt.Errorf("gpu: int8 index of %d rows exceeds the device's 32-bit dispatch grid", n)
	}
	// A corpus upload is the one allocation here big enough to exhaust device
	// memory, and the device layer reports OOM as a loud panic (MustBuf) rather
	// than a silently unusable buffer. Recover it into an error so EnableGPU
	// declines and the index keeps scoring on the CPU — which is what
	// ann.Backend promises ("falls through to the tiers below on any error").
	// anncuda has had this at all three sites; annmetal did not (audit C-04).
	//
	// The buffers are declared BEFORE the defer so a partial allocation is
	// released rather than leaked. anncuda registers its recover before the
	// allocations but its release defer after them, so a panic part-way through
	// leaks whatever already succeeded — on the one path where device memory is
	// by definition short. ReleaseBuf ignores the zero Buffer, so the loop is
	// safe over the ones that were never assigned.
	var codes, scl, qi8, qscale, kbuf, nbuf, mbuf, kkbuf, out gpu.Buffer
	defer func() {
		if r := recover(); r != nil {
			for _, buf := range []gpu.Buffer{codes, scl, qi8, qscale, kbuf, nbuf, mbuf, kkbuf, out} {
				b.dev.ReleaseBuf(buf)
			}
			idx, err = nil, fmt.Errorf("gpu: device upload failed: %v", r)
		}
	}()
	if m != nil {
		// The whole mapping, rounded up to whole pages (the OS maps whole pages, so the tail is addressable; Metal
		// drops a trailing partial page), wrapped without a copy and bound at the codes' offset.
		page := os.Getpagesize()
		size := (len(m.mapping) + page - 1) / page * page
		codes = b.dev.NewBufferNoCopy(unsafe.Pointer(&m.mapping[0]), size).At(m.offset)
	} else {
		codes = gpu.NewBufferOf(b.dev, bq)
	}
	scl = gpu.NewBufferOf(b.dev, scales)
	qi8 = gpu.NewBufferOf(b.dev, make([]int8, dim))
	qscale = gpu.NewBufferOf(b.dev, []float32{0})
	kbuf = gpu.NewBufferOf(b.dev, []uint32{uint32(dim)})
	nbuf = gpu.NewBufferOf(b.dev, []uint32{uint32(n)})
	mbuf = gpu.NewBufferOf(b.dev, []uint32{0})
	kkbuf = gpu.NewBufferOf(b.dev, []uint32{0})
	out = b.dev.NewBufferLen(n)
	return &metalI8Index{
		b: b, n: n, dim: dim, mapped: m != nil,
		codes: codes, scales: scl, qi8: qi8, qscale: qscale, kbuf: kbuf, nbuf: nbuf, mbuf: mbuf, kkbuf: kkbuf, out: out,
	}, nil
}

type metalI8Index struct {
	b      *metalBackend
	n, dim int
	mapped bool       // codes is a no-copy view of the index's file mapping (NewI8IndexMapped)
	codes  gpu.Buffer // [n*dim] int8 (resident, or the mapping's pages)
	scales gpu.Buffer // [n] f32
	qi8    gpu.Buffer // [dim] int8 (reused per query)
	qscale gpu.Buffer // [1] f32 (reused)
	kbuf   gpu.Buffer // [1] u32: dim
	nbuf   gpu.Buffer // [1] u32: n
	mbuf   gpu.Buffer // [1] u32: the batch's M, rewritten per batch
	kkbuf  gpu.Buffer // [1] u32: the top-k's k, rewritten per batch
	out    gpu.Buffer // [n] f32 (reused)
	batch  batchScratch
	mu     sync.Mutex
}

// batchScratch is the device scratch ScoreBatch and TopKBatch reuse across calls (memory campaign item 10): it was
// allocated and released on every call, an M × N score matrix each time. It grows to the largest batch seen and is
// released by Close. A batch whose score matrix would exceed batchScratchMaxBytes is served from per-call buffers
// instead, so one huge batch does not pin its matrix for the index's lifetime.
type batchScratch struct {
	m      int        // queries the buffers below hold
	qi8    gpu.Buffer // [m*dim] int8
	qscale gpu.Buffer // [m] f32
	scores gpu.Buffer // [m*n] f32 — ScoreBatch's output, TopKBatch's device-only matrix
	k      int        // top-k width idxOut/scoreOut hold (for m queries)
	idxOut gpu.Buffer // [m*k] u32
	topOut gpu.Buffer // [m*k] f32
}

// batchScratchMaxBytes bounds the score matrix a batch keeps cached between calls.
const batchScratchMaxBytes = 256 << 20

func (s *batchScratch) release(dev interface{ ReleaseBuf(gpu.Buffer) }) {
	for _, b := range []gpu.Buffer{s.qi8, s.qscale, s.scores, s.idxOut, s.topOut} {
		dev.ReleaseBuf(b)
	}
	*s = batchScratch{}
}

// batchBuffers returns scratch for M queries (and, when k > 0, an M × k top-k output): the cached scratch, grown if
// it is too small, or — past batchScratchMaxBytes — fresh buffers the caller releases with done. Panics from the
// device allocator (OOM) propagate to the caller's recover. Call with x.mu held.
func (x *metalI8Index) batchBuffers(M, k int) (s *batchScratch, done func()) {
	dev := x.b.dev
	// alloc sizes s for M queries. It records the size only once every buffer exists, and on a panic (OOM) releases
	// what it made, so s never claims a capacity its buffers lack.
	alloc := func(s *batchScratch) {
		defer func() {
			if r := recover(); r != nil {
				s.release(dev)
				panic(r)
			}
		}()
		s.qi8 = gpu.NewBufferOf(dev, make([]int8, M*x.dim))
		s.qscale = dev.NewBufferLen(M)
		s.scores = dev.NewBufferLen(M * x.n)
		s.m, s.k = M, 0
	}
	if 4*M*x.n > batchScratchMaxBytes {
		tmp := &batchScratch{}
		release := func() { tmp.release(dev) }
		func() {
			defer func() {
				if r := recover(); r != nil {
					release()
					panic(r)
				}
			}()
			alloc(tmp)
			if k > 0 {
				tmp.k = k
				tmp.idxOut = gpu.NewBufferOf(dev, make([]uint32, M*k))
				tmp.topOut = dev.NewBufferLen(M * k)
			}
		}()
		return tmp, release
	}
	s = &x.batch
	if s.m < M {
		s.release(dev)
		alloc(s)
	}
	if k > 0 && (s.k < k || s.idxOut.Len() < s.m*k) {
		dev.ReleaseBuf(s.idxOut)
		dev.ReleaseBuf(s.topOut)
		s.idxOut, s.topOut, s.k = gpu.Buffer{}, gpu.Buffer{}, 0
		idxOut := gpu.NewBufferOf(dev, make([]uint32, s.m*k))
		func() {
			defer func() {
				if r := recover(); r != nil {
					dev.ReleaseBuf(idxOut)
					panic(r)
				}
			}()
			s.topOut = dev.NewBufferLen(s.m * k)
		}()
		s.idxOut, s.k = idxOut, k
	}
	return s, func() {}
}

// quantizeBatch quantizes the queries into s's shared buffers (no host staging copy on unified memory).
func (x *metalI8Index) quantizeBatch(queries [][]float32, s *batchScratch) error {
	K := x.dim
	qi8, qscale := s.qi8.Int8s(), s.qscale.Floats()
	for m, q := range queries {
		if len(q) != K {
			return fmt.Errorf("gpu: batch query %d dim %d != index dim %d", m, len(q), K)
		}
		qscale[m] = quantizeRowInt8(q, qi8[m*K:(m+1)*K])
	}
	return nil
}

// Score dynamically quantizes q on the host (byte-identical to linalg's
// quantizeRowInt8), dispatches the GEMV, and copies the scores back. Serialized:
// the reused scratch buffers are per-index, and one command queue runs serially.
func (x *metalI8Index) Score(q []float32, dst []float32) error {
	if len(q) != x.dim {
		return fmt.Errorf("gpu: query dim %d != index dim %d", len(q), x.dim)
	}
	if len(dst) != x.n {
		return fmt.Errorf("gpu: dst len %d != index n %d", len(dst), x.n)
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	qscale := quantizeRowInt8(q, x.qi8.Int8s())
	x.qscale.Floats()[0] = qscale
	// One SIMD-group per row: launch N×W threads, threadgroup a multiple of W so SIMD-groups
	// never straddle a threadgroup boundary (j = gid/W is then the row, exactly, no bound check).
	W := x.b.gemvW
	tg := 8 * W // 256 at W=32; ≤ maxTotalThreadsPerThreadgroup
	x.b.runLocked(x.b.gemv, x.n*W, tg, x.codes, x.qi8, x.scales, x.kbuf, x.qscale, x.out)
	copy(dst, x.out.Floats())
	return nil
}

// ScoreBatch scores M = len(queries) queries against all N rows in a single
// dispatch of the batched GEMM — the throughput win over calling Score in a loop.
// dst is [M*N] row-major (dst[m*N+j]). The quantized queries and the M × N output
// live in device scratch reused across calls (batchScratch).
func (x *metalI8Index) ScoreBatch(queries [][]float32, dst []float32) (err error) {
	M := len(queries)
	if M == 0 {
		return nil
	}
	N := x.n
	if len(dst) != M*N {
		return fmt.Errorf("gpu: batch dst len %d != M*N %d", len(dst), M*N)
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	// Same OOM-to-error contract as NewI8Index (audit C-04): an M*N output can be
	// large — 1 GB at N=1e6, M=256, the advertised shape.
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("gpu: batch scratch allocation failed: %v", r)
		}
	}()
	s, done := x.batchBuffers(M, 0)
	defer done()
	if err := x.quantizeBatch(queries, s); err != nil {
		return err
	}
	x.b.runGEMM(M, N, x.dim, x.codes, s.qi8, x.scales, x.kbuf, x.nbuf, s.qscale, s.scores, x.mbuf)
	copy(dst, s.scores.Floats()[:M*N])
	return nil
}

// TopKBatch scores the batch with the same tiled GEMM, then selects each query's top-k ON
// THE DEVICE (topk_rows), so only M*k hits are read back — not the full M*N score matrix,
// which is neither copied to nor allocated on the host (at N=1e6, batch=256 that matrix is
// ~1 GB). The scores are the same int32 dot ScoreBatch produces, and the device selection
// uses topHits's exact (score-desc, index-asc) order, so the result is the SAME top-k set.
// k above topkMaxK returns an error and QueryBatch falls back to the ScoreBatch path.
func (x *metalI8Index) TopKBatch(queries [][]float32, k int) (hits [][]ann.Hit, err error) {
	M := len(queries)
	if M == 0 {
		return [][]ann.Hit{}, nil
	}
	N := x.n
	if k <= 0 || k > topkMaxK || k >= N || N < topkMinN {
		return nil, fmt.Errorf("gpu: topk declined (k=%d max %d, n=%d min %d) — fall back", k, topkMaxK, N, topkMinN)
	}
	x.mu.Lock()
	defer x.mu.Unlock()
	// Same OOM-to-error contract as NewI8Index (audit C-04); the score matrix alone is M*N floats.
	defer func() {
		if r := recover(); r != nil {
			hits, err = nil, fmt.Errorf("gpu: topk scratch allocation failed: %v", r)
		}
	}()
	s, done := x.batchBuffers(M, k)
	defer done()
	if err := x.quantizeBatch(queries, s); err != nil {
		return nil, err
	}
	x.kkbuf.SetU32(uint32(k))
	x.b.runGEMM(M, N, x.dim, x.codes, s.qi8, x.scales, x.kbuf, x.nbuf, s.qscale, s.scores, x.mbuf)
	// one threadgroup per query (M groups of topkTG threads), reducing the score matrix → M*k.
	x.b.runLocked(x.b.topk, M*topkTG, topkTG, s.scores, x.nbuf, x.kkbuf, s.idxOut, s.topOut)

	idxs := s.idxOut.U32s()
	scs := s.topOut.Floats()
	hits = make([][]ann.Hit, M)
	for m := range M {
		h := make([]ann.Hit, k)
		for r := range k {
			h[r] = ann.Hit{Index: int(int32(idxs[m*k+r])), Score: float64(scs[m*k+r])}
		}
		hits[m] = h
	}
	return hits, nil
}

// Close releases this index's device buffers, its batch scratch included (the shared device stays alive for other
// indexes; the process holds one Metal device). For a mapped index the codes buffer only wraps the mapping, which
// stays the FlatI8's to unmap (after this).
func (x *metalI8Index) Close() error {
	x.mu.Lock()
	defer x.mu.Unlock()
	for _, b := range []gpu.Buffer{x.codes, x.scales, x.qi8, x.qscale, x.kbuf, x.nbuf, x.mbuf, x.kkbuf, x.out} {
		x.b.dev.ReleaseBuf(b)
	}
	x.batch.release(x.b.dev)
	return nil
}

// quantizeRowInt8 replicates linalg's (unexported) per-row int8 quantizer exactly:
// scale = maxAbs/127, dst[k] = round(q[k]/scale) clamped to ±127; all-zero input →
// scale 0. Kept byte-identical so the GPU int8 dot equals the CPU one.
func quantizeRowInt8(a []float32, dst []int8) (scale float32) {
	var maxAbs float32
	for _, v := range a {
		if v < 0 {
			v = -v
		}
		if v > maxAbs {
			maxAbs = v
		}
	}
	if maxAbs == 0 {
		for k := range dst {
			dst[k] = 0
		}
		return 0
	}
	scale = maxAbs / 127
	inv := 1.0 / scale
	for k, v := range a {
		x := math.Round(float64(v * inv))
		if x > 127 {
			x = 127
		} else if x < -127 {
			x = -127
		}
		dst[k] = int8(x)
	}
	return scale
}
