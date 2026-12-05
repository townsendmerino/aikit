package linalg

import "sync"

// Cache-blocked + register-blocked f32 GEMM (dst[M,N] = a[M,K]·b[N,K]ᵀ, the BT /
// PyTorch [out,in] layout). This is the shared home for the blocked kernel — both the
// public MatmulBT / MatmulBTInto and the encoder's transformer matmuls route through it,
// so there is one tiling implementation, not two. It was hoisted out of the encoder once
// the public MatmulBT (a naive dot-per-output span that re-streamed b from DRAM per
// a-row) measured ~7% of peak at prefill shapes — every kit consumer of MatmulBT, not
// just the encoder, was paying for the missing cache blocking.

// Tile defaults. Tuned via the M10 sweep for the 8x4 NEON kernel (BenchmarkMatmulTile_*).
//
// Why 32×32×768: kBlock=768 matches the transformer hidden dim, so K=768 projections run
// a single k-tile (zero k-loop overhead) and K=3072 (fc2) takes 4 tiles of 768 — far less
// overhead than 24 tiles of 128. A 32×768 a-tile (96 KB) + 32×768 b-tile (96 KB) + 32×32
// output (4 KB) fit an M-series P-core L1 for the whole nBlock iteration. kBlock MUST be a
// multiple of 4 (NEON 4-lane load); nBlock benefits from a multiple of 8 (the 8x4 unroll).
const (
	mBlockDefault = 32
	nBlockDefault = 32
	kBlockDefault = 768
)

func zeroSpanF32(s []float32) {
	clear(s)
}

// MatmulBTInto computes dst[M,N] = a[M,K]·b[N,K]ᵀ via the cache+register-blocked kernel,
// SERIALLY (no goroutines), overwriting dst (which must have len ≥ M*N). It is the entry
// for callers that own their own parallelism — the encoder row-splits a batch across
// cores and wants each matmul serial; goinfer's batch/vision paths likewise. For
// process-level column parallelism use MatmulBT. Experimental surface.
//
// Output contract: zeroes dst internally; do not pre-zero. Covers dst[:M*N]; it clears that span, then accumulates into it.
func MatmulBTInto(dst, a, b []float32, M, K, N int) {
	checkMatmulBT("MatmulBTInto", len(a), len(b), len(dst), M, K, N)
	zeroSpanF32(dst[:M*N])
	blockedFill(a, b, dst, M, K, N, 0, N, mBlockDefault, nBlockDefault, kBlockDefault)
}

// blockedFill accumulates a[M,K]·b[N,K]ᵀ into dst[i, n] for rows i∈[0,M) and columns
// n∈[nStart,nEnd). dst MUST be zero in that region at entry (the k-tile loop accumulates).
// Splitting on the column range is what lets MatmulBT fan the same kernel across workers
// (each owns a disjoint [j0,j1)); MatmulBTInto calls it once over [0,N). On arm64 it folds
// row pairs through the 2×8 register kernel (Dot2x8); the odd final row, the <8-col tail,
// and all non-arm64 use the Dot8x4/Dot4x4/scalar path via accumRowRange.
func blockedFill(a, b, dst []float32, M, K, N, nStart, nEnd, mBlock, nBlock, kBlock int) {
	// Large K: pack b's 8-row groups into a contiguous low-stride buffer first. At large
	// K the 8 b-rows a Dot2x8 reads simultaneously sit K·4 bytes apart and collide in L1
	// cache sets (associativity conflicts) — packing them ~kBlock·4 apart kills that,
	// lifting K=4096 prefill 46%→68% and the encoder's own K=3072 fc2 +15%. Below
	// packKThreshold the copy cost isn't worth it (K=768 b-rows are already close), so
	// those keep the unpacked path. has2x8Kernel gates packing to arm64: packedFill runs
	// Dot2x8/Dot8x4 over the packed buffer, and Dot2x8 is the NEON asm only on arm64 (the
	// scalar fallback elsewhere would be slower than amd64's AVX2 unpacked path). The AVX2
	// packed path waits on §2.4.
	//
	// BIT-IDENTICAL claim, corrected: packing is bit-identical to the unpacked path only
	// when packKBlockFor(K) == kBlockDefault (768) — i.e. K%768==0 (K=1536, 3072, ...),
	// where packing changes nothing but memory layout, not k-tiling (verified: 0/65536
	// mismatched bits at K=1536 and K=3072, TestAdHoc-style check in
	// matmul_blocked_pack_bench_test.go). For K%768!=0 (packKBlockFor returns 1024 —
	// this ALREADY includes today's K=2048 and K=4096, not just the K==1024 case added
	// below), the pack tile is a DIFFERENT width than the unpacked path's 768, so the two
	// accumulate K in a different grouping — numerically equivalent (a few ULP, nowhere
	// near the encoder's own 5e-3/0.9999 cosine parity bar) but not bit-for-bit. The
	// original comment here overstated this for the K%768!=0 cases already in production;
	// corrected 2026-09-14 rather than left to mislead the next reader.
	//
	// K==1024 is a deliberate exception below packKThreshold, not a rounding error: it is
	// the ONE K in [768,2048) whose single pack tile (packKBlockFor(1024)=1024) is itself
	// an exact power of two, which is what makes packedFill's anti-conflict stride pad
	// (packStridePad) fire at all — the pad, not packing per se, is where the win lives.
	// Measured on an M1 Pro (benchstat, n=5, p=0.008 throughout): -30.8% to -33.7% across
	// M=8..256, N=768/1024/3072, real and robust — this is bge-large-en-v1.5/bge-m3/
	// mxbai-embed-large-v1's exact hidden_size, so their QKV/output/FFN-in projections all
	// hit this. The rest of the gap (K=1152..1920) was ALSO measured and is NOT the same
	// case, though NOT for the reason first written here: K=1152/1280's remainder chunks
	// (128, 256) ARE themselves powers of two and DO get packStridePad, yet still only
	// return flat-to-6% (several not statistically significant) — so it is not "missing
	// the pad on an odd remainder." Tried routing that remainder through the plain
	// unpacked path instead (packedFillLeftoverSplit, matmul_blocked_leftover_bench_test.go)
	// on the theory that a small chunk's fixed per-chunk overhead (buffer copy setup, a
	// second Dot2x8/Dot8x4 dispatch round) was the cost, not the pad's absence —
	// MEASURED NEGATIVE: a wash against plain full-packing at 4 of 7 K values, a real but
	// tiny win at 2 (K=1408 -0.9%, K=1664 -2.1%), and worse at one (K=1920 +2.4%). So the
	// K=1152..1920 range stays a real, if modest, ceiling regardless of how the remainder
	// chunk is handled — this stays a single named K==1024 exception, not a general
	// "round up to the nearest power of two" or "split the remainder" rule.
	// See linalg/matmul_blocked_pack_bench_test.go and matmul_blocked_leftover_bench_test.go.
	if packedKTiling(K, nEnd-nStart) {
		packedFill(a, b, dst, M, K, N, nStart, nEnd, packKBlockFor(K))
		return
	}
	for i0 := 0; i0 < M; i0 += mBlock {
		iEnd := min(i0+mBlock, M)
		for n0 := nStart; n0 < nEnd; n0 += nBlock {
			nTileEnd := min(n0+nBlock, nEnd)
			for k0 := 0; k0 < K; k0 += kBlock {
				kEnd := min(k0+kBlock, K)
				kSpan := kEnd - k0
				k4 := kSpan / 4
				i := i0
				if has2x8Kernel {
					// arm64: fold row PAIRS through the 2×8 register kernel — each
					// b-load feeds 2 FMLAs (vs 1 in the 1×8 Dot8x4) across 16 live
					// accumulators. 8-col groups go through Dot2x8; the <8-col n-tail
					// (and any odd final row, below) reuse accumRowRange.
					nEndAligned8 := n0 + ((nTileEnd-n0)/8)*8
					var s [64]float32
					for ; i+1 < iEnd; i += 2 {
						a0 := &a[i*K+k0]
						a1 := &a[(i+1)*K+k0]
						n := n0
						for ; n < nEndAligned8; n += 8 {
							Dot2x8(a0, a1,
								&b[n*K+k0], &b[(n+1)*K+k0], &b[(n+2)*K+k0], &b[(n+3)*K+k0],
								&b[(n+4)*K+k0], &b[(n+5)*K+k0], &b[(n+6)*K+k0], &b[(n+7)*K+k0],
								k4, &s)
							for r := range 2 {
								ii := i + r
								base := r * 32
								for j := range 8 {
									sum := s[base+j*4] + s[base+j*4+1] + s[base+j*4+2] + s[base+j*4+3]
									for k := k4 * 4; k < kSpan; k++ {
										sum += a[ii*K+k0+k] * b[(n+j)*K+k0+k]
									}
									dst[ii*N+n+j] += sum
								}
							}
						}
						accumRowRange(a, b, dst, i, K, N, k0, k4, kSpan, n, nTileEnd)
						accumRowRange(a, b, dst, i+1, K, N, k0, k4, kSpan, n, nTileEnd)
					}
				}
				// amd64: sweep 3-row groups through the 12-accumulator 3×4 kernel
				// first (no-op elsewhere, and on arm64 the 2×8 path above has already
				// taken the row pairs). Whatever it does not consume — 1 or 2 rows —
				// falls through to the single-row path below.
				i = blockRows3x4(a, b, dst, i, iEnd, K, N, k0, k4, kSpan, n0, nTileEnd)
				for ; i < iEnd; i++ {
					accumRowRange(a, b, dst, i, K, N, k0, k4, kSpan, n0, nTileEnd)
				}
			}
		}
	}
}

// accumRowRange computes dst[i, n] += Σ_{k∈[k0,k0+kSpan)} a[i,k]·b[n,k] for n∈[nStart,
// nEnd), via the 8-col Dot8x4 kernel, a 4-col Dot4x4 tail, and a scalar column tail. k4 =
// kSpan/4. The single-row body, shared by blockedFill's odd-row and <8-col-tail cases.
func accumRowRange(a, b, dst []float32, i, K, N, k0, k4, kSpan, nStart, nEnd int) {
	aRowPtr := &a[i*K+k0]
	n := nStart
	nEndAligned8 := nStart + ((nEnd-nStart)/8)*8
	// dot8ColsInto returns the eight totals directly. On amd64 dotFMA8 already
	// reduces in-register, so the old [32]float32 partial-sum round trip was 128
	// bytes of zeroing plus 32 adds of which 24 added literal 0.0 (~7.4% of the
	// kernel at K=768). On arm64 the four lanes per column are real partial sums and
	// dot8ColsInto folds them in this same left-to-right order.
	var cols [8]float32
	for ; n < nEndAligned8; n += 8 {
		dot8ColsInto(aRowPtr,
			&b[n*K+k0], &b[(n+1)*K+k0], &b[(n+2)*K+k0], &b[(n+3)*K+k0],
			&b[(n+4)*K+k0], &b[(n+5)*K+k0], &b[(n+6)*K+k0], &b[(n+7)*K+k0],
			k4, &cols)
		s0, s1, s2, s3 := cols[0], cols[1], cols[2], cols[3]
		s4, s5, s6, s7 := cols[4], cols[5], cols[6], cols[7]
		for k := k4 * 4; k < kSpan; k++ {
			av := a[i*K+k0+k]
			s0 += av * b[n*K+k0+k]
			s1 += av * b[(n+1)*K+k0+k]
			s2 += av * b[(n+2)*K+k0+k]
			s3 += av * b[(n+3)*K+k0+k]
			s4 += av * b[(n+4)*K+k0+k]
			s5 += av * b[(n+5)*K+k0+k]
			s6 += av * b[(n+6)*K+k0+k]
			s7 += av * b[(n+7)*K+k0+k]
		}
		dst[i*N+n+0] += s0
		dst[i*N+n+1] += s1
		dst[i*N+n+2] += s2
		dst[i*N+n+3] += s3
		dst[i*N+n+4] += s4
		dst[i*N+n+5] += s5
		dst[i*N+n+6] += s6
		dst[i*N+n+7] += s7
	}
	nEndAligned4 := nStart + ((nEnd-nStart)/4)*4
	var sums [16]float32
	for ; n < nEndAligned4; n += 4 {
		dot4x4(aRowPtr,
			&b[n*K+k0], &b[(n+1)*K+k0], &b[(n+2)*K+k0], &b[(n+3)*K+k0],
			k4, &sums)
		s0 := sums[0] + sums[1] + sums[2] + sums[3]
		s1 := sums[4] + sums[5] + sums[6] + sums[7]
		s2 := sums[8] + sums[9] + sums[10] + sums[11]
		s3 := sums[12] + sums[13] + sums[14] + sums[15]
		for k := k4 * 4; k < kSpan; k++ {
			av := a[i*K+k0+k]
			s0 += av * b[n*K+k0+k]
			s1 += av * b[(n+1)*K+k0+k]
			s2 += av * b[(n+2)*K+k0+k]
			s3 += av * b[(n+3)*K+k0+k]
		}
		dst[i*N+n+0] += s0
		dst[i*N+n+1] += s1
		dst[i*N+n+2] += s2
		dst[i*N+n+3] += s3
	}
	for ; n < nEnd; n++ {
		var s float32
		for k := range kSpan {
			s += a[i*K+k0+k] * b[n*K+k0+k]
		}
		dst[i*N+n] += s
	}
}

// B-panel packing for large K (see the dispatch in blockedFill). packKThreshold is the K
// above which packing's copy cost is repaid by avoiding L1 associativity conflicts.
const packKThreshold = 2048

// packedKTiling reports whether blockedFill takes the packed path (packedFill at packKBlockFor(K)) for K over a
// column span of cols, rather than the unpacked one at kBlockDefault. It is the single predicate both blockedFill and
// the fused int8 path (kBlockFusedQ8) decide on, so the two cannot pick different k-tilings: the fused path's
// bit-identity to DequantizeRowsInt8Into + MatmulBTInto rests on it. The conditions and why each exists are in
// blockedFill's comment.
func packedKTiling(K, cols int) bool {
	return has2x8Kernel && (K >= packKThreshold || K == 1024) && cols >= 8
}

// packKBlockFor picks the packed k-tile. When K is a multiple of the unpacked default
// (768 — the transformer dims), packing reuses 768 so the k-tiling, and thus the f32
// accumulation order, is IDENTICAL to the unpacked path — the encoder's K=3072 fc2 stays
// bit-for-bit equal. For other K (e.g. 4096) there is no bit-identity constraint (not an
// encoder shape), so it uses 1024, the measured large-K optimum (4096 prefill 61%→68%).
func packKBlockFor(K int) int {
	if K%kBlockDefault == 0 {
		return kBlockDefault
	}
	return 1024
}

// packStridePad spaces the 8 packed b-rows apart by an extra 16 f32 (64 B, one
// cache line) WHEN the natural stride kSpan is a power of two (perf-campaign item
// 24). A power-of-two kSpan makes the 8 rows' same-k lines land in too few L1 sets
// on the M1 P-core (128 KB L1D, 256 sets: a 4096 B stride = 1024 f32 wraps 8 rows
// onto 2 sets, a 4-way conflict). This is REACHABLE — packKBlockFor returns 1024
// for K%768≠0, i.e. every large encoder's fc2 (hidden 1024 → K=4096: bge-large,
// mxbai-large). Measured 8% on the isolated 2×8 kernel at kSpan=1024; padding to
// 65 lines makes all 8 rows distinct. A 4-float pad is too small (<1 line, can't
// move a row to a new set). The pad is unused space between rows, never read — so
// this is bit-identical to the unpadded pack (TestMatmulBT_matchesNaive at K=4096).
const packStridePad = 16

// packBufPool recycles the 8×(kBlock+pad) pack buffer (≤ 8·(1024+16) f32 = 32.5 KB).
// MatmulBT fans packedFill across goroutines; each gets its own buffer from the pool.
var packBufPool = sync.Pool{New: func() any { s := make([]float32, 8*(1024+packStridePad)); return &s }}

// packedFill is blockedFill's large-K path: for each contiguous group of 8 output columns
// it copies those 8 b-rows' k-strip into a low-stride buffer (rows kBlock apart, not K
// apart) and runs Dot2x8/Dot8x4 over the packed buffer — same kernels, same accumulation
// order, just conflict-free b loads. The loop is n→k→pack→i so the pack is amortised over
// all M rows. The <8-column remainder (only when N%8≠0; never for the transformer dims)
// falls back to the unpacked path. dst must be zero in [nStart,nEnd) at entry.
func packedFill(a, b, dst []float32, M, K, N, nStart, nEnd, kBlock int) {
	bufp := packBufPool.Get().(*[]float32)
	defer packBufPool.Put(bufp)
	bPack := *bufp

	n0 := nStart
	for ; n0+8 <= nEnd; n0 += 8 {
		for k0 := 0; k0 < K; k0 += kBlock {
			kEnd := min(k0+kBlock, K)
			kSpan := kEnd - k0
			k4 := kSpan / 4
			// Space the rows by a cache line when kSpan is a power of two (item 24).
			stride := kSpan
			if kSpan&(kSpan-1) == 0 {
				stride += packStridePad
			}
			for bi := range 8 {
				copy(bPack[bi*stride:bi*stride+kSpan], b[(n0+bi)*K+k0:(n0+bi)*K+kEnd])
			}
			p0, p1, p2, p3 := &bPack[0], &bPack[stride], &bPack[2*stride], &bPack[3*stride]
			p4, p5, p6, p7 := &bPack[4*stride], &bPack[5*stride], &bPack[6*stride], &bPack[7*stride]
			i := 0
			var s [64]float32
			for ; i+1 < M; i += 2 {
				Dot2x8(&a[i*K+k0], &a[(i+1)*K+k0], p0, p1, p2, p3, p4, p5, p6, p7, k4, &s)
				for r := range 2 {
					ii := i + r
					base := r * 32
					for j := range 8 {
						sum := s[base+j*4] + s[base+j*4+1] + s[base+j*4+2] + s[base+j*4+3]
						for k := k4 * 4; k < kSpan; k++ {
							sum += a[ii*K+k0+k] * b[(n0+j)*K+k0+k]
						}
						dst[ii*N+n0+j] += sum
					}
				}
			}
			for ; i < M; i++ {
				var s8 [32]float32
				Dot8x4(&a[i*K+k0], p0, p1, p2, p3, p4, p5, p6, p7, k4, &s8)
				for j := range 8 {
					sum := s8[j*4] + s8[j*4+1] + s8[j*4+2] + s8[j*4+3]
					for k := k4 * 4; k < kSpan; k++ {
						sum += a[i*K+k0+k] * b[(n0+j)*K+k0+k]
					}
					dst[i*N+n0+j] += sum
				}
			}
		}
	}
	if n0 < nEnd { // <8-column remainder via the unpacked path
		blockedFill(a, b, dst, M, K, N, n0, nEnd, mBlockDefault, nBlockDefault, kBlockDefault)
	}
}
