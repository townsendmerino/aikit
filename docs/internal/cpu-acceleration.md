# CPU & SIMD acceleration (internal notes)

How aikit's pure-Go compute is accelerated, where it lives, how to test it, and
the open micro-kernel follow-ups. Internal/maintainer notes — the user-facing
story is the README + godoc.

> **This doc is CPU/SIMD only.** The WebGPU backend left aikit in the v0.4.0 split
> (it carries the cgo `webgpu` dependency, which the core excludes) and lives in
> `goinfer/backend/webgpu`. aikit's native Metal/CUDA backends are the `gpu/`
> modules.

---

## Two layers

**1. `linalg/` — the shared SIMD kernels (public package).** The single home for
the hand-written assembly, used by both `encoder` and goinfer's decoder. Dispatch
by build tag + runtime CPU detection:

| Arch  | Files | Kernel |
|-------|-------|--------|
| arm64 | `linalg/dot_arm64.{go,s}`, `dot_i8*_arm64.s`, `dot_w4a8_arm64.s`, `dotprod_arm64_*.go` | NEON; int8 `dotI8` upgrades to `SDOT` on DotProd-capable CPUs (runtime HWCAP); `dotW4A8GroupsSDOT` is the fused int4×int8 decode kernel (nibble-unpack prologue + the `dot_i8dp` SDOT body) |
| amd64 | `linalg/dot_amd64.{go,s}`, `dot_w4a8_amd64.s`, `quant_w4a8_amd64.go` | AVX2+FMA (`dotFMA`/`dotFMA4`/`dotFMA8`), int8 `dotI8AVX2` (VPMOVSXBW+VPMADDWD), and `dotW4A8GroupsAVX2` — the fused int4×int8 decode kernel (nibble-unpack prologue + the `dotI8AVX2` sign-extend body); runtime CPUID/XGETBV detect, scalar fallback |
| other | `linalg/dot_generic.go`, `dot_other.go` | portable scalar |

On top of the dot kernels, `linalg` provides:
- `Dot`, `Dot4x4`, `Dot8x4`, `Dot2x8`, `MatmulBT` (f32 column-parallel),
  `MatmulBTInto` (serial). **`MatmulBT`/`MatmulBTInto` are cache + register blocked**
  (`matmul_blocked.go`: 32×32×768 tiles over the Dot8x4/Dot2x8 kernels) at every M; the
  small-shape naive span was removed so a result does not depend on M. This blocked GEMM is the single
  shared home — the encoder's transformer matmuls and other kit consumers route
  through it (it was hoisted out of the encoder once the un-blocked `MatmulBT`, which
  re-streamed `b` per a-row, measured ~7% of peak at prefill shapes). `Dot2x8` (arm64
  NEON) is the MR×NR register kernel inside it: 2 a-rows × 8 b-rows, 16 accumulators
  held across the K loop so each b-load feeds 2 FMLAs — vs `Dot8x4`'s 1×8, which was
  load- and latency-bound (≈40% of the *measured* 95.4 GFLOPS M1-Pro f32 ceiling;
  `BenchmarkGEMMPeakFraction` + the `fmaPeakARM64` ceiling probe gate this). It
  computes each dot in `Dot8x4`'s accumulation order (bit-identical), so the blocked
  GEMM differs from the naive span only by f32 reassociation; `MatmulBTAcc64` stays
  f64-exact. Column shards are 8-aligned, so `SetParallelWidth` stays numerically inert.
  `blockedFill` enters the kernel through `dot2x8Fold` (arm64: `dotNEON2x8Fold`), which
  takes one a-row pair across a whole strip of 8-column groups and finishes each group
  in assembly: the fold of its 16 four-lane accumulators, the K%4 leftover terms and the
  add into dst, in the order the Go loop it replaced ran them, so the bits are the same.
  At K=768 that epilogue is small beside the k-loop; at an attention head's K (64-128)
  it was a third to almost half of the call (follow-up 15).
  amd64 has the same shape of kernel for its own tile: `blockRows3x4` takes a row
  triple across a strip of 4-column groups in one `dotFMA3x4Fold` call (follow-up 16).
  At **K≥2048** the blocked path (arm64) first **packs** each 8-row b-group into a
  contiguous low-stride buffer (`packedFill`): at large K the simultaneously-read b-rows
  are K·4 bytes apart and collide in L1 cache sets, so packing them ~kBlock apart kills
  the conflicts (prefill 46%→69%, K=3072 fc2 +15%) — bit-identical (same values, same
  order), via a pooled buffer. K=768 dims stay unpacked (already low-stride); amd64 stays
  on the unpacked AVX2 path (AVX2 packing deferred). A **padded pack stride** breaks the
  power-of-two L1 conflict when kSpan is a power of two (item 24): **−9.8%/−10.7%/−8.8%
  on large-encoder fc2** on `apple-m1pro` — arm64-only, and it measured as pure noise on
  `nvidia-rtx2070s` where the whole function is dead code (see perf-dead-ends §6.1 for
  why that flat sweep was a signal, not a null result).
- **`packedFillQ8` / `MatmulBTQ8Fused` — the int8-weight twin of the packed path**
  (`matmul_blocked_q8.go`, arm64). It widens each int8 weight to f32 **inside** the pack
  tile — the ≤32 KB L1-resident buffer above — instead of materializing the whole
  `[N,K]` f32 weight first, so the ~0.9 GB/forward `deqW` DRAM round-trip is gone.
  Bit-identical to `DequantizeRowsInt8Into` + `MatmulBTInto` (the widen value and
  k-tiling match; `TestMatmulBTQ8Fused_bitIdentical`, mutation-checked). The encoder Q8
  path routes here on arm64 (`FusedQ8Applies`, gated on `HasFusedQ8Kernel` + `N%8==0`):
  **−28%/−10%/−4.8%/−2.0% end-to-end at L=8/64/256/512** on `apple-m1pro`, 1/M-shaped
  (the widen is fixed per forward). The dispatch mirrors BOTH f32 parallel axes —
  columns for small M, rows for large M — so each worker runs the fused kernel over a
  small row block and never opens `packedFill`'s missing-m-blocking gap (item 23). amd64
  keeps the vectorized dequant-then-GEMM path (`HasFusedQ8Kernel` false there).
- The quant matmuls: `matmulBTQ8` (int8 weights), `matmulBTQ4` (int4 group, f32
  activations — prefill path), **W8A8** (`matmulBTW8A8` + the zero-alloc
  `…Into(ws *Workspace)` and the fused W8A8 batch, now `MatmulBTBatchInto`), and **W4A8**
  (`matmulBTW4A8`, int4 weights × int8 activations — the int4 *decode* path).
  See `quant.go`, `workspace.go`, `quant_w4a8*.go`. Since LS6 the raw-slice forms
  are unexported as their last consumer moves to `WeightMat` (`matmulBTQ4`,
  `matmulBTW4A8` and the GGUF K-quant pair first); a consumer reaches each kernel
  through `WeightMat.MatmulBTInto`.
- `DequantizeRowsInt8Into` — bulk int8→f32 weight widen (`float32(q)*scale` per
  element), vectorized both arches: amd64 AVX2 (`VPMOVSXBD`+`VCVTDQ2PS`+`VMULPS`,
  32/iter), arm64 NEON (`dequant_i8_arm64.s`, `SXTL/SXTL2`→`SCVTF`→`FMUL`, 16/iter).
  Bit-identical to the scalar loop. This is item 22's fix (a); `packedFillQ8` above is
  fix (b), which fuses the same widen into the pack so the full f32 matrix never lands.
- Dispatch knobs: `SetParallelThreshold` (MAC count to parallelize above) and
  `SetParallelWidth` (cap fan-out shards, for P/E straggler control) — both
  numerically inert (output columns are partitioned). (`pool.go`, the optional
  per-`Workspace` spin-then-park worker pool this used to name, was PULLED —
  see perf-dead-ends §8.1. `workspace.go` spawns per call, and since audit M-08
  hands the shards out from an atomic counter rather than one fixed slice each.)

**2. `encoder/` — the encoder's matmul orchestration.** `encoder/linalg.go` is now
thin: `matmulBTInto` hands the work
to `linalg.MatmulBTInto` (the shared blocked GEMM), with a lone-forward row-parallel
path (`parallel.go`, each worker calling `linalg.MatmulBTInto` on its row block). The
tiling + register kernels moved to `linalg`;
`encoder/linalg_q8.go` is its int8 variant; `encoder/parallel.go` row-splits a
**single** `Encode` across cores (gated by an atomic in-flight-forward counter +
its own `parallelThreshold`, so `EncodeBatch` — already core-saturated at the
document level — stays serial per forward). This is separate from `linalg`'s
knobs above.

**Parity invariant (both layers):** parallelization and re-blocking partition
*output columns/rows* — each output is computed by one worker doing the full
K-reduction — so they're **bit-identical** to the serial path, not just within
tolerance. Tests assert exact equality.

---

## Status

- **amd64 AVX2 validated on Linux (2026-06-02, Ryzen 7 3700X, Zen 2, Go 1.26.3).**
  Every `AVX2|Dot` test PASSes with `hasAVX2=true`, no SIGILL, `-race` clean; the
  single-row and register-blocked kernels bit-match the scalar reference. Numbers
  + the one tuning finding below.
- **Perf campaign landed (v0.5.0–0.5.2)** in `linalg`: zero-alloc W8A8 decode
  (`Workspace`/`…Into`), batched W8A8 (now `MatmulBTBatchInto`), serial-decode
  threshold + `SetParallelThreshold`/`SetParallelWidth`, the spin-park pool, and
  the column-outer W8A8 re-block (weight reused across M rows). See CHANGELOG.
  goinfer's end-to-end decode is the arbiter for those (warm microbenches mislead).
- **2026-07 CPU perf campaign (arbited across two boxes).** The CPU/SIMD-relevant
  kernel outcomes are folded into this doc: item 22a (`DequantizeRowsInt8Into` NEON
  widen, **3.43×** kernel on `apple-m1pro`), item 22b (`packedFillQ8` fused widen,
  −28%/−10%/−4.8% forward), item 24 (padded pack stride, −9.8% fc2, arm64-only). The
  full audit trail is archived under `archive/perf-campaign-2026-07/`; the two Amdahl
  decompositions are `perf-amdahl-apple-m1pro.md` (6P+2E, §5 "what transferred") and
  `perf-amdahl-linux-amd64.md`, meant to be read side by side; and every kernel idea
  that was tried and did NOT ship — item 37 outer-product, item 25, pre-packing weights
  — is in `perf-dead-ends.md` with its mechanism and number. **The one-line rule from
  that work:** on `apple-m1pro` `dotNEON2x8` is at ~95% of FMLA peak, so the f32 kernel
  is compute-bound and no load-reduction lever helps here even where the amd64 analysis
  said it would (perf-dead-ends §2).
- **2026-12 prompt-prefill audit (goinfer's f32 attention path).** The "~95% of FMLA
  peak" figure above is the K=768 figure. At the K an attention head gives the same
  kernel (K = head dim, 64-128) the f32 matmul ran at 18-26 GMAC/s serial against 36
  at K=512, because the per-call epilogue ran in Go; two of the softmax's passes were
  scalar; and the fused attention tile around them kept a megabyte score block per
  caller tile and computed keys a causal row masks. All of it is fixed bit-identically
  (follow-up 15): the fused tile is **1.4-2.4× faster** serial at prefill shapes on an
  Apple M1 Pro, 16 GB, and goinfer's 3,900-token prefill of a 0.5B model is 1.33×
  faster from this side alone.
- **`ann.FlatI8.EnableGPUShardSplit` (CPU∥GPU shard-split QueryBatch) — shipped
  2026-08-20, real win bounded and share/box/scale-dependent, NOT the ~1.5-1.7×
  the whole-corpus throughput ratio implied.** Follow-on from the July 2026 GPU
  crossover finding (M×N readback fixed by fusing top-k on-device; see
  `archive/perf-campaign-2026-07/perf-campaign-2026-07-28.md`): split the corpus
  into a device-resident shard and a CPU-scored shard, score both CONCURRENTLY
  per `QueryBatch` call, merge. The premise (measured on `apple-m1pro` at
  N=100k/batch=64: CPU 2.3k q/s, Metal 3.4k q/s, "neither saturates DRAM, so
  splitting should be roughly additive") assumed CPU and GPU are close in
  speed. Measuring the actual shard-split path — not just the whole-corpus
  numbers it was extrapolated from — on both boxes shows that assumption only
  holds sometimes:
  - **`apple-m1pro` (Metal): real, modest wins, mostly positive.** At
    N=100,000/batch=64, `metal`-only is 3548 q/s; `cpu+metal` at share=0.60
    (60k-row GPU shard) is 4485 q/s (**1.26×** over GPU-only). At
    N=10,000/batch=256, `metal`-only 23,776 q/s → `cpu+metal` share=0.35
    34,803 q/s (**1.46×**, the best case measured). But batch=1 is always
    worse than CPU-simd alone (GPU dispatch overhead isn't amortized at one
    query), and a badly-chosen share can lose to GPU-only outright (N=10,000/
    batch=64, share=0.60: 15,804 q/s vs `metal`-only's 19,726 — **0.80×**).
  - **`nvidia-rtx2070s` (CUDA): wins only at small N, actively HURTS at
    N=100,000.** At N=100,000/batch=64, `cuda`-only is 33,386 q/s
    (**30×** over CPU's 1108 q/s — this box's CPU/GPU gap is an order of
    magnitude larger than the M1's ~1.5×). Every tested share LOSES to
    GPU-only there: share=0.60 gives 6,906 q/s (**0.21×** of GPU-only),
    share=0.35 gives 4,228 q/s (**0.13×**) — the CPU shard, even at 35-40% of
    the corpus, takes far longer than CUDA's much larger complementary share,
    so the `sync.WaitGroup` merge waits on the slow side and the combined
    result is WORSE than just using CUDA alone. At N=10,000 (CPU/GPU gap only
    ~6×), the same technique genuinely helps: `cuda`-only 38,083 q/s →
    `cpu+cuda` share=0.60 44,513 q/s (**1.17×** over GPU-only, and the best
    absolute number in the whole sweep).
  - **The one-line rule:** shard-split is worth it only when CPU and GPU
    throughput are within roughly the same order of magnitude for that N —
    check the box's own `Query`/`QueryBatch` crossover numbers first. When the
    GPU is 10×+ faster than CPU at the N in question (CUDA at N≥100k on this
    box), giving the CPU ANY meaningful share of the corpus makes it the
    bottleneck and shard-split should not be used. `gpuShare` is not
    auto-tuned (see `EnableGPUShardSplit`'s doc comment) — pick it from a
    measurement like this one, per box, per N, not from the whole-corpus
    throughput ratio.
  - Correctness held everywhere measured (`parity=true`, exact-CPU-matching
    recall, on both boxes, all shares, all batches) — this is a throughput
    finding, not a correctness one. Full sweep:
    `docs/bench-records/crossover-{metal,cuda}.jsonl` (`Backend:
    "cpu+metal"`/`"cpu+cuda"` rows), reproducible via
    `AIKIT_GPU_BENCH=1 go test ./gpu/annmetal/... -run Crossover` (and the
    CUDA mirror in `gpu/anncuda`).
- **`WeightMat` int4 storage now has three representation policies, fixed at
  construction (audit M-22, aikit side; CHANGELOG `[1.41.0]`).**
  1. **Canonical-only** (`WrapInt4` with `LayoutCanonical`) — packed nibbles + per-group scales, the
     original storage. Every accessor works; `Int4()` returns them.
  2. **"Both"** (canonical `WrapInt4` + `RepackInt4Row4`/`RepackInt4SplitHalf`) — canonical
     PLUS the arch-specific repacked layout (row4 on arm64/NEON, split-half on
     amd64/AVX2), the pre-M-22 fast-matmul path. Costs 2× the nibbles (row4
     also 2× the scales, since split-half shares scales unrepacked). Unchanged
     by M-22 — same bytes, same dispatch order, same code path.
  3. **Repacked-only** (`RepackInt4InPlace` with `LayoutRow4`/`LayoutSplitHalf`,
     or `WrapInt4` with that layout for already-repacked bytes; since LS6 one
     constructor and one in-place repack, `PreferredInt4Layout` naming the layout)
     — ONLY the repacked layout, no canonical bytes resident at all. The
     memory win M-22 exists for. The in-place constructors permute the
     caller's own q4/q4s bytes using one quad's (row4) or one row's
     (split-half) worth of scratch — never a second tensor-sized array —
     because both layouts are fixed permutations LOCAL to one quad/row; a
     loader that wants canonical to never exist in the heap at all can instead
     stream a checkpoint's bytes straight into repacked order via the
     exported per-quad/per-row primitives (`RepackInt4Row4Quad`+
     `RepackInt4Row4ScalesQuad`, `RepackInt4SplitHalfRow`) into a fresh
     destination buffer.
  <br>**The rule that keeps `Int4()` safe across all three: `Int4()` means
  "canonical bytes present", not "this tensor is int4".** A repacked-only
  WeightMat is int4 (`Kind()` returns `"int4"`, `IsInt4()` returns `true`,
  `Int4Layout()` names which layout) but `Int4()`'s `ok` is `false` there,
  deliberately — a GPU consult or any other canonical-bytes-only caller reads
  through `Int4()`, and `ok=true` with a nil slice would be the worst
  outcome. Ask `IsInt4()`/`Int4Layout()` for "is/which int4"; ask `Int4()`
  only when canonical bytes specifically are needed. `Row()` is
  layout-independent (identical output across all three policies, bit-exact
  to `DequantizeRowInt4`), so a repacked-only tensor still answers `.Row()`
  correctly — the property that makes a tied embedding table (per-token
  `.Row()` reads AND matmul-as-LM-head) a valid repacked-only candidate, not
  an exception requiring "both".
  <br>Aikit-side only: no loader in this repo calls the new constructors on a
  real checkpoint yet. The goinfer-side adoption (which tensors qualify, when
  to prefer streaming over in-place) is a documented follow-up, not done here
  — see the M-22 entry in `docs/audit-2026-09-10.md`.
- **Split-half now serves M>1 — a split-half-only WeightMat can serve prefill,
  not just decode (audit M-22 follow-up, CHANGELOG `[Unreleased]`, measurement
  pending `nvidia-rtx2070s`).** Before this, `WeightMat.MatmulBTW4A8Into`
  panicked at M>1 for a split-half-only tensor by design — there was no
  canonical fallback and no split-half kernel above M=1. goinfer wants
  split-half-only on amd64 CPU boxes (the parked +2.10% decode win, whose
  memory cost repacked-only removes — +624.8 MiB on a 1.5B), and every such
  box prefills, so this closed the gap: a split-half-input variant of the
  S-01b AVX2 tile (`dotW4A8SplitHalfTile4RowAVX2`), instruction-for-
  instruction the canonical tile's register-blocked body with only the
  nibble-unpack prologue swapped for split-half's (no `VPUNPCKLBW`/
  `VPUNPCKHBW` — see `dotW4A8SplitHalfAVX2`'s own comment for why the layout
  makes that unpack unnecessary). Bit-identical to the canonical tile by
  construction, the same way `dotW4A8SplitHalfAVX2` is bit-identical to
  `dotW4A8FoldAVX2`.
  <br>**`WeightMat.MatmulBTW4A8Into`'s split-half dispatch by M:**

  | M | kernel |
  |---|---|
  | M=1 | `matmulBTW4A8SplitHalfInto` — the decode kernel, `dotW4A8SplitHalfAVX2`, one call per output |
  | M≥4, the `M&^3` tile-eligible rows | `matmulBTW4A8SplitHalfMultiInto` → `dotW4A8SplitHalfTile4RowAVX2` — one weight-row unpack shared across 4 activation rows |
  | any M, the `M%4` remainder (this is ALL of M when 2≤M<4) | `matmulBTW4A8SplitHalfMultiInto` → `dotW4A8SplitHalfAVX2`, one activation row at a time — the same per-row kernel M=1 uses, just fed from the already-quantized batch rather than a fresh single-row quantize |

  K%32==0 is a hard guard at every M (no ragged-tail path, matching the M=1
  kernel's own contract) — `PreferredInt4Layout`'s split-half gate already refuses a tensor
  that doesn't satisfy this at construction, so a split-half-only WeightMat
  can never present a bad K to any of these three rows.
  <br>The batched q‖k‖v / gate‖up W4A8 entry (since LS6 the int4 path of
  `MatmulBTBatchInto`, internally `matmulBTW4A8Batch`) gained a
  `SplitHalf []byte` field on its op (scales are `Scales`, shared with
  canonical — never repacked), routed at M=1 through the same
  `dotW4A8SplitHalfAVX2` kernel with NO quad-alignment carve-out (unlike
  `Row4`, split-half doesn't interleave rows, so a `SplitHalf` op serves its
  entire requested column range or none of it). The batch path still has no
  tile for EITHER repacked layout, so a `SplitHalf` op at M>1 still panics
  inside it (`MatmulBTBatchInto` runs such a batch per op instead),
  naming split-half in the message too — this is seam-completeness for
  a currently-unreachable case (goinfer's batch callers are both M=1), not a
  new capability.
  <br>Verified on real AVX2 hardware via a linux/amd64 container under QEMU
  (nobara was unreachable this session): `go build`/`go vet` clean, the new
  bit-identity/M-consistency/batch tests all green, and the full
  `go test ./linalg/...` suite green with `-race` (one unrelated pre-existing
  test, `TestFMAPeakAMD64_empirical`, fails under QEMU — it infers a clock
  speed from measured GFLOPS and TCG emulation runs nowhere near real
  clock rates, not a regression). The perfgate VERDICT/measurement itself
  still needs real hardware and is recorded as pending in the CHANGELOG.
  <br>**Acceptance bar, pre-registered before nobara measures it.** The tile exists so a
  split-half-only tensor can serve M>1 without falling behind canonical, not to speed prefill up.
  In a 4-row tile the nibble unpack is already amortized over four activation rows, so the two
  VPUNPCK per group the M=1 kernel deletes are worth roughly a quarter as much per MAC here;
  expect the tile within a few percent of the canonical tile, possibly inside the spread. Bar: at
  M≥4, not slower than the canonical tile beyond the run's spread; at M=1, the existing +2.1%
  decode at zero extra RSS (goinfer L5's measurement, on the same box).
- **`linalg.MatmulBT`/`MatmulBTInto`: K=1024 packing exception, dequant BCE hints — shipped
  v1.43.0.** Full numbers in CHANGELOG `[1.43.0]`; summary here since it's a real dispatch-rule
  change, not just a kernel tweak. The large-K pack path's win turned out to hinge on whether K's
  pack tile is itself a power of two (what makes `packStridePad`'s anti-conflict stride fire) —
  K=1024 wins strongly despite sitting below `packKThreshold`(2048), so it ships as a named
  exception rather than a lowered threshold; K=1152..1920 (one 1024-tile plus an awkward
  remainder) stayed flat even with a dedicated leftover code path, so that idea is NOT shipped
  (`matmul_blocked_leftover_bench_test.go` keeps the measured-negative `packedFillLeftoverSplit` as
  a record). Real entry point, stashed/unstashed: **−31.15%** (`MatmulBTInto`, `p=0.008 n=5`,
  `apple-m1pro`). NOT bit-identical to the unpacked path (pack tile width 1024 vs 768 accumulates
  K in a different grouping) — worst delta ~5.5e-5, inside the encoder's own parity bar. Same
  release: `embed/gguf_dequant.go`'s Q4_K/Q5_K/Q2_K/Q3_K/IQ2_S/IQ3_S block writers got `s[:n:n]`-
  style bounds-check-elimination hints on the hot output write — bit-identical, IQ2_S/IQ3_S/Q5_K
  the biggest movers (−58%/−63%/−19%, `apple-m1pro`, `benchstat` n=5).
- **`late.MaxSim`: pair query tokens through `Dot2x8` on arm64 — geomean −45.5% latency.** The
  existing 8-doc-row batching (`Dot8x4`, audit M-20) re-streamed the doc side once per query
  token; on arm64 two query tokens now share each 8-row kernel call via `Dot2x8` instead (the same
  2-row×8-col register kernel `matmul_blocked.go`'s packed GEMM uses), so doc reads are amortized
  across a pair of queries. NOT bit-identical to the per-pair `Dot` — now two independent,
  compounding ~1-ULP reassociation sources (doc-batching, query-pairing) instead of one;
  `TestMaxSim_batchedMatchesPerPair` gates it, plus even-query-count and cross-query-contamination
  checks added with the pairing. Measured (`apple-m1pro`, `BenchmarkMaxSim`, nQ=32, d=128, n=5):
  nDoc=64/256/1024 all **−43% to −47%** (`p=0.008` throughout), zero allocations before and after.
- **`linalg.HammingRows`: NEON kernel for arm64, the two real production shapes only.** `words==4`
  (dim 256, Model2Vec) and `words==12` (dim 768, CodeRankEmbed/BERT) get a hand-written NEON kernel
  (`hamming_arm64.s`) alongside `hammingRowsGeneric`'s own per-word-count specialization for the
  same two shapes: `VCNT` processes 16 bytes/instruction vs one `OnesCount64` call per 8, measured
  **~3×** over the already-specialized generic Go path (`apple-m1pro`, n=100k: 56µs vs 177µs at
  d256, 163µs vs 535µs at d768). The `.s` file's general (arbitrary-words) entry is NOT dispatched
  — its 8-bit-per-NEON-lane popcount accumulator overflows silently once `words>=64` (dim>~4032;
  confirmed via a differential test against `hammingRowsGeneric` with maximally-differing input:
  words=64 wrapped 4096 to 0) — `hamming_arm64.go`'s dispatcher only calls the NEON path for
  words==4/12 and falls back to the portable, overflow-free Go path otherwise, with the buggy
  general path left in the `.s` file annotated as unreachable pending an accumulator fix (periodic
  widen). A reminder that `bits.OnesCount64` being intrinsified on arm64 (VCNT+VADDV, the reason
  this file's `!arm64` sibling once said "arm64 needs no assembly here") is not the same claim as
  "NEON can't beat the intrinsic" — it can, by processing more bytes per instruction than the
  scalar-per-word intrinsic does.
- **A manual "unroll-by-4 for bounds-check elimination" pattern, applied broadly across a batch of
  reviewed changes, measured to do NOTHING on this compiler/hardware in the cases checked.**
  `ann.scanFlat`/`HNSW.scoreInto`'s fixed 8-iteration sum-fold and `embed.L2Normalize`'s
  accumulate/normalize loops were unrolled on the theory that a manual bounds hint
  (`_ = v[n-1]`) lets `prove` drop the per-element check. Checked directly with
  `-gcflags="-d=ssa/check_bce/debug=1"`, before vs. after: **identical bounds-check counts** —
  there was nothing to eliminate (the compiler already proved these in-range from the surrounding
  constant-size array / already-bounded loop var). Benchmarked anyway: no measurable speedup
  (within ~1-3% noise, one D1024 sample ~11% SLOWER). Reverted rather than shipped as an
  "optimization"; kept only where a change was independently justified (e.g. `clear()` for a
  manual zero loop). Record it here so the same idea isn't re-tried assuming a different compiler
  version changes the answer without re-measuring.

### AVX2 kernel numbers (Ryzen 7 3700X, `-bench 'Dot'`, MB/s)

| K     | scalar `DotGo` | single-row `dotFMA` | Dot4x4   | Dot8x4        |
|-------|---------------:|--------------------:|---------:|--------------:|
| 64    | 7.4 GB/s       | 14.3 (1.9×)         | 30.8     | 35.3          |
| 768   | 8.1 GB/s       | 44.2 (5.5×)         | 51.9     | **86.5**      |
| 3072  | 8.4 GB/s       | 49.9 (5.9×)         | 51.4     | 40.5 ⚠        |

Single-row AVX2 is ~6× scalar at the linear-layer widths; register-blocking adds
a-reuse on top (`Dot8x4` peaks 86.5 GB/s at K=768). **⚠ `Dot8x4` regresses at
K=3072** — below `Dot4x4` and even single-row — the 8 live YMM accumulators plus
streamed b-rows exceed what stays hot at large K. See follow-up §1.

---

## Testing

The SIMD kernels and their differential tests live in `linalg/`:

```bash
# Kernel correctness — AVX2 asm bit-matches the scalar reference (all tail sizes).
# TestAVX2_detection logs hasAVX2; on a non-AVX2 box the asm tests SKIP.
go test ./linalg/ -run 'AVX2|Dot|W8A8|Batch|ParallelWidth' -v

# Race-clean parallelism (parallel matmul, W8A8 pool, width).
go test -race ./linalg/

# Kernel throughput.
go test ./linalg/ -run XXX -bench 'Dot|MatmulBTW8A8|DecodePool' -benchmem

# asmdecl validates every asm stack offset vs the Go signatures (CI runs this).
go vet ./linalg/
```

Encoder-level (forward-pass parity + single-forward parallelism):

```bash
go test -race ./encoder/...            # incl. parallel.go exactness + threshold benches
go test ./encoder/ -run XXX -bench 'MatmulParallel|MatmulSerial' -benchmem
```

Model-dependent encoder tests (golden cosine vs CodeRankEmbed) skip cleanly when
the checkpoint is absent (CI), and run when `testdata/encoder-model` is present.

---

## Open follow-ups (aikit, CPU-only)

1. **`Dot8x4` large-K cliff — already mitigated at the call site; now documented
   on the public kernel.** `Dot8x4` wins at mid-K (~768) but loses to `Dot4x4`
   past it (the K=3072 regression above). The encoder does NOT hit this: its
   blocked matmul tiles K at `kBlockDefault=768` (encoder/linalg.go), which is
   exactly `Dot8x4`'s peak — `fc2` (K=3072) runs as 4×768 strips, not one 3072
   strip. So there's no call-site heuristic to add; the M10 tile tuning already
   handles it. The real exposure was the *public* `linalg.Dot8x4` godoc not
   warning external callers — now fixed (it documents the cliff and the
   "tile K to ≤~768" guidance). Revisit only if a profile shows a real caller
   feeding it large-K rows.
2. **AVX-512 path** (optional, Zen 4 / recent Intel). 16-wide, more registers;
   AVX2 already covers ~all amd64 since 2015 and AVX-512 brings downclocking
   caveats, so low priority. Same shape: CPUID leaf 7 detect, `dot_amd64.s`
   entry points, `hasAVX512` gate.
3. **Per-head attention — QK^T parallelization CLOSED; scores·V vectorized
   instead.** End-to-end CPU profile of `Model.Encode` on real weights (~500-tok
   input, `BenchmarkEncode_singleLong`) overturned the microbench-driven premise:
   QK^T is already SIMD and only ~2.6% of `Encode`, so parallelizing it across
   heads (144 spawns/forward) chases nothing. The actual hotspot was the **scores·V
   context accumulation** — a scalar triple-loop (`ctx = scores · V` per head) that
   was the single hottest line at ~⅓ of `Encode`. Fixed by folding a per-head V
   transpose into the extract and routing scores·V through the SIMD `matmulBTInto`
   (A·Bᵀ), in both `selfAttention` and `selfAttentionBatched`. Bit-exact (golden
   cosine 1.0, batch==single, `-race` clean). The win is the L² term, so it scales
   with sequence length: **~2.85× single `Encode`** at ~500 tokens, neutral (no
   regression) at ~80-token rerank passages where scores·V is a small share.
   *Follow-up — DONE, and this line was stale:* `forward_q8.go` no longer has the
   scalar scores·V loop. Both its attention paths route QKᵀ and scores·V through
   `s.mm` — `forward_q8.go:180,185` (single) and `:247,253` (batched) — which
   dispatches to `matmulBTInto` or an attached backend, exactly as the f32 sibling
   does.
4. **amd64 AVX2 `MatmulBTW4A8` kernel** — ✅ **DONE** (`dot_w4a8_amd64.s`,
   `quant_w4a8_amd64.go`). The fused int4×int8 decode kernel now exists for amd64
   too: the same nibble-unpack prologue feeding the proven `dotI8AVX2`
   sign-extend body (VPMOVSXBW+VPMADDWD+VPADDD) — fully signed, no
   unsigned-offset trick, since the nibbles are centered to int8 in-register
   first. Gated by `hasAVX2`; non-AVX2 amd64 and non-DotProd arm64 keep the
   scalar `dotW4A8Scalar`. **Validated on a Zen 2 box (Ryzen 7 3700X, AVX2, no
   VNNI):** matches the scalar oracle bit-for-bit, race-clean; at M=1 decode it
   lands ~1.7–1.9× of W8A8 and ~32× faster than `MatmulBTQ4` — on par with the
   arm64 SDOT kernel (~2.0–2.3×).
   - **The VNNI variant — BUILT, MEASURED, SHIPPED 2026-08-26 (`2a7199a`).**
     `VPDPBUSD`, one instruction replacing the VPMOVSXBW+VPMADDWD pair, behind
     its own CPUID+XGETBV gate. This entry predicted it "can't be validated on
     the Zen 2 box"; that stayed true — neither local machine can execute it
     (Ryzen 3700X is Zen 2, the other box is arm64), so it was written and run
     on a VNNI-capable Xeon in a cloud session (`hasAVX512VNNIVL=true`
     confirmed via CPUID/XGETBV, not assumed). Correctness first: the
     scalar-oracle tests pass on real VNNI silicon
     (`TestAVX512VNNI_dotW4A8FoldAVX512VNNI_matchesScalar`,
     `..._dispatchesThroughEveryTier`, `TestW4A8_dotMatchesScalar`).
     **THE NUMBERS**, at `TestW4A8OpsPerByte`'s own shape (K=5120, group=32,
     N=17408 → 55.7 MB, well past that box's L3, so it extends the existing
     harness rather than measuring something else), three separate runs:

     | run | hot AVX2 | hot VNNI | hot | cold AVX2 | cold VNNI | cold | cold GB/s |
     |--:|--:|--:|--:|--:|--:|--:|--:|
     | 1 | 15.28 | 19.10 | **1.250×** | 11.96 | 13.37 | **1.117×** | 7.48→8.36 |
     | 2 | 15.61 | 19.25 | **1.233×** | 11.96 | 13.76 | **1.151×** | 7.48→8.60 |
     | 3 | 15.47 | 18.96 | **1.226×** | 10.04 | 11.13 | **1.109×** | 6.27→6.96 |
     | 4 | — | — | **1.280×** | 10.16 | ~12.90 | **1.270×** | — |

     (GMAC/s. Run 4 was added when the harness's own gate was being proved;
     its cold VNNI figure is derived from the reported ratio and baseline.)

     **The question this answers is whether the hot win survives going cold** —
     §8.9's issue-width probe had already found the AVX2 kernel with idle issue
     slots while streaming from DRAM, exactly the shape where a wider
     instruction should buy nothing. **It survives. How much of it survives is
     NOT settled by these four runs**, and the first three alone would have
     overstated the confidence:

     - **Hot is settled**: 1.226–1.280× across all four, ±2.2% about the mean.
     - **Cold is real but unsettled**: 1.109–1.270×, ±6.8%. Above 1.0 in 4/4,
       so the win itself is not in question — its size is.
     - **Survival** (cold gain ÷ hot gain) is therefore **47%, 65%, 48%, 96%**.
       An earlier revision of this entry read the first three as "compressed to
       roughly half." Run 4 breaks that; the honest range is ~47–96%, which is
       too wide to support any claim about the compression factor.

     **The obvious explanation for run 4 does not hold.** A high ratio usually
     means a depressed baseline, but run 4's cold AVX2 (10.16) is within 1% of
     run 3's (10.04) — the *VNNI* cold figure is what moved, 11.13 → ~12.90
     (+16%) at an essentially identical baseline. So this is genuine variance in
     the measured quantity, not a ratio artifact, and it cannot be dismissed.

     **Trust the hot ratio; do not quote a cold one.** Cold AVX2 swings
     10.04–11.96 GMAC/s across the runs (~19%) on a shared/virtualized cloud
     host — the same hazard that blew a 600s CI timeout on the measurement
     harnesses (the AIKIT_HARNESS gate in `dd28f90` exists for it). Pairing
     within a run fixes that for the hot ratio but demonstrably not for the
     cold one. **Settling the cold number needs quiet silicon, not more runs on
     this host.** Until then: "VNNI is ~1.25× hot and measurably faster cold" is
     supported; any specific cold multiplier is not.

     **Scope, so this is not over-read.** It answers the SIMD-width question
     only. It says nothing about the thread-scaling gap this campaign already
     flagged as the larger lever, and `dotW4A8`'s VNNI path is NOT
     bit-identical to its AVX2 one (1e-5 relative to the scalar oracle, the
     same bar AVX2 meets) — so amd64 now has two W4A8 result classes split by
     VNNI+VL. `dotI8`'s VNNI tier is exact on every path (integer, no
     reassociation) and carries no such caveat.

     **Reproducible in-tree:** `w4a8_vnni_opsperbyte_bench_test.go`, gated on
     `harnessOnly(t)` as its first statement — before the `hasAVX2` /
     `hasAVX512VNNIVL` checks, so the skip reason is the harness gate rather
     than the hardware. Verified both directions (skips bare, runs under
     `AIKIT_HARNESS=1`), so it does not reintroduce the CI timeout `dd28f90`
     added that gate to stop. Run it with:
     `AIKIT_HARNESS=1 go test ./linalg/ -run TestW4A8VNNIOpsPerByte -v`
   - **The batched VNNI tiles (2026-12).** At M ≥ 8 and group 32 a VNNI core
     runs `w4a8TileRowsVNNI`: `dotW4A8Tile16PairVNNI` (sixteen activation rows
     as eight ZMM row pairs, read from a packed tile) and `dotW4A8Tile8RowVNNI`
     (eight rows, YMM), over weight rows taken in 256 KB blocks. Rows past the
     last multiple of eight take the per-row kernel. Each output is
     bit-identical to `dotW4A8FoldAVX512VNNI`'s, so a result does not depend on
     M, and the AVX2 tile goes on declining on a VNNI core. Timed on a 4-vCPU
     Emerald Rapids cloud VM only; the CHANGELOG entry has the figures. Neither
     reference box can execute the tiles, and CI checks them only when the
     runner drawn has VNNI: there `TestDotW4A8TileVNNI_bitIdenticalToFold` and
     `TestW4A8TileRowsVNNI_bitIdenticalToPerRow` run where they otherwise
     skip, and `TestMatmulBTW4A8_MConsistent` goes through the tiles.
     Elsewhere, run the linux/amd64 test binary under Intel SDE (`-icx` or
     `-spr`) from the package directory, because several tests read the
     package's sources.
   - **Ops-per-byte measured, 2026-08-19** (`linalg/w4a8_opsperbyte_bench_test.go`,
     requested from goinfer after Qwen3.8-27B CPU decode measured 2.55× slower than
     an Ollama/Q4_K_M engine on the same Ryzen 7 3700X — the parallelization
     threshold and the quant format's byte-count were each ruled out first, at
     ×5-1200 headroom and ~11% respectively, neither close to 2.55×). Measured on
     the same box: `dotW4A8FoldAVX2` at the FFN gate/up/down shape (K=5120)
     achieves **16.62 GMAC/s hot** (L1-resident) and **15.90 GMAC/s cold**
     (streaming 55.7 MB, forcing real DRAM reads) — cold is only **1.05× slower
     than hot**, at 9.94 GB/s against this box's ~51 GB/s DDR4-3200 peak. Neither
     regime is memory-bound; the kernel is compute-limited at both — **on ONE
     THREAD**, which is the qualification this paragraph used to omit. S-08.1
     later measured that box's read bandwidth directly: it SATURATES AT TWO
     THREADS (30.5 GB/s) and then declines slightly, and the ~51 GB/s figure is
     a DDR4-3200 spec ceiling reached at ~60%. So "compute-limited" holds per
     core and does NOT extend to a fanned-out decode, where 9.94 GB/s per worker
     crosses the real ceiling by three or four workers.
     Against `dotI8AVX2` (same K, no nibble-unpack prologue, no per-group scale
     fold) at 51.20 GMAC/s hot, `dotW4A8FoldAVX2` is **3.08× slower per MAC** —
     the measured cost of int4's unpack + fold, achieving only ~32% of that
     reference's throughput.
     The marginal-FMA issue-width probe (`priors-microgpt-c.md` §1) on the cold
     kernel gives ratio **0.91 — NOT issue-limited**: idle execution-port
     capacity exists even while streaming from DRAM, so the bottleneck is not
     raw instruction/uop count competing for ports. Leading hypothesis, from the
     assembly (not yet perf-counter-confirmed — `perf` wasn't available on the
     measurement box): `dotW4A8FoldAVX2` accumulates into **one** f32 register
     (`Y10`, via `VFMADD231PS` every one of the 160 groups) — a serial RAW
     dependency chain across the whole K-loop, unlike `dotI8AVX2`'s **four**
     independent accumulators, whose own comment states they exist specifically
     to break this exact chain ("issue independently"). A single accumulator
     caps the loop at roughly one iteration per FMA-latency cycle count
     regardless of free ports — consistent with "not issue-limited" (ports are
     idle) yet still far below `dotI8AVX2`'s throughput (latency-bound, not
     issue-bound).
     It answered no: `dotW4A8FoldAVX2` is not close to `dotI8AVX2`'s achievable
     throughput on this box, so quant-format work is not the next step.
     **The obvious fix was tried and measured negative** — a 4-independent-
     accumulator variant (mirroring `dotI8AVX2` exactly) was built same-day,
     passed correctness (1e-5 rel-err vs the scalar oracle and vs the
     production kernel), and moved throughput by ~1%, inside noise (hot
     +1.4%, cold −1.0%). The dependency-chain hypothesis was wrong, or at
     least not dominant: "not issue-limited" from the marginal-FMA probe only
     rules out FMA-port contention specifically, not contention on a
     different port — the nibble-unpack prologue (8 shuffle/logic ops/group)
     is the more likely remaining suspect, unproven. Recorded as a measured
     dead end, not a re-triable one: `perf-dead-ends.md` §8.9.
     **Follow-up, same day — the unpack suspicion confirmed and quantified,
     but it's only half the story.** A diagnostic-only kernel (weights
     pre-unpacked to one int8/weight instead of packed nibbles — never
     shippable, it doubles the weight footprint) held everything else fixed
     (single accumulator, per-group scale-fold) and isolated the unpack cost
     directly: 295ns production → 188ns unpack-free → 106ns `dotI8AVX2`
     reference. Removing unpack alone recovers **1.57×**; the remaining
     **1.77×** to the reference is the per-group scale-fold
     (`VCVTDQ2PS`+`VBROADCASTSS`+`VFMADD231PS`, 3 instructions/group) that
     `dotI8AVX2` doesn't pay either (one overall scale, not per-32-group).
     Roughly a 57/43 split of the total overhead — no third factor: unpack +
     scale-fold fully account for the gap to `dotI8AVX2`. Diagnostic kernel
     removed after recording the number (same disposition as the accumulator
     experiment). Next lever considered, NOT started: a cheaper unpack
     sequence via `VPMADDUBSW` on raw unsigned nibbles (ggml's usual AVX2 Q4
     trick), skipping the explicit center-then-widen this kernel does.
     **Worked the saturation math before touching assembly** (`dotI8AVX2`'s
     own comment defers `VPMADDUBSW` for full int8×int8 over exactly this
     risk): the concern is general u8 range (max product magnitude
     `2×255×128=65,280`, over int16's ±32,767 ceiling), but a 4-bit nibble
     caps the unsigned operand at 15, not 255 — worst case
     `2×15×128=3,840`, over 8× inside the ceiling regardless of activation
     values. **Provably safe, no saturation risk.** But the instruction-count
     win is smaller than the naive "skip 4 ops" framing suggests: raw
     (uncentered) nibbles compute `Σnib·act`, not the true `Σ(nib-8)·act`,
     so a per-group correction `8·Σact` has to be added back somewhere.
     Handled optimally — precomputing `Σact` per group ONCE per token
     (mirroring `QuantizeActivationsInto`'s existing "quantize once, reuse
     across all N rows" pattern, since the activation row is shared across
     every weight row in one M=1 matmul) rather than recomputing it per
     row — the realistic count is **18 instructions/group vs the current
     20** (~10%, not the ~50% removing 4 ops alone implied), and getting
     even that needs a real calling-convention change to `MatmulBTW4A8Into`
     (a precomputed per-group activation-sum array threaded through), not a
     drop-in kernel swap like the two prior experiments. Given §8.9's
     accumulator experiment already measured a plausible-sounding
     instruction-count argument land at ~0% real speedup, a ~10% reduction
     needing an API change was judged not worth building blind — **stopped
     here, not built**, math and estimate recorded so it isn't re-derived
     from scratch if revisited. VNNI (`VPDPBUSD`) remains the more promising
     lever if a VNNI-capable box ever becomes available — one instruction
     class removes the unpack-widen AND the scale-fold's separate convert
     step, not just the unpack. Full numbers and the revised recommendation:
     goinfer's `docs/measurements/aikit-w4a8-opsperbyte.md`, answering
     `docs/prompts/aikit-w4a8-ops-per-byte.md`.
     **Cross-ISA status (2026-08-24) — this entry is amd64-scoped; three of its
     conclusions INVERT on arm64/NEON, measured in the later campaign** (full
     record: goinfer's `docs/task-w4a8-neon-bandwidth.md`):
     (1) the accumulator dead end does not transfer — `dotW4A8FoldSDOT` was
     latency-bound where this kernel is port-bound, a 2-accumulator NEON variant
     measured a real 1.4-1.47x, and the shipped fix (`dotW4A8SplitHalf4Row`,
     v1.26.0: split-half repacked layout + 4-row interleave, one accumulator per
     real row, bit-identical fold order) landed 1.6-1.75x isolated —
     `perf-dead-ends.md` §8.9's companion note carries the same narrowing;
     (2) the marginal-FMA issue-width probe is demoted to a hint, never a
     decision input — 0-for-2: here it pointed away from the true (shuffle-port)
     bottleneck, and on arm64 its original "issue-limited, ratio 1.11" reading
     failed to reproduce on a settled box (~0.99-1.03 across 4 re-runs);
     (3) the uncentered-`Σact` idea got its arm64 trial after all — a decoupled
     correction-pass shape measured 0.972x on NEON, consistent with this entry's
     stopped-not-built call; folding the correction into a repacked layout
     remains the only sanctioned retry. The VNNI paragraph above is unaffected
     (still hardware-gated, still amd64's most promising lever).

5. **`packedFill` m-blocking (item 23) — DEFERRED WITH MEASUREMENT, not dead.**
   `packedFill` re-reads the a-panel once per 8-column group (it lost `blockedFill`'s
   m-blocking). On `apple-m1pro` serial `packedFill` still runs at 75–81% of the
   ~42 GMAC/s kernel peak (fc2 M512/M690), so the a-re-read is one bounded contributor
   to a ~20% gap it shares with the compute-overlapping b-copy and the reduce. The
   m-blocking fix trades a-reads for redundant b-re-packing — a wash-risk core-GEMM
   restructure for a sub-gap win, so it is **not built**. Note the Q8 path already
   sidesteps it: `MatmulBTQ8Fused` row-splits large M so each worker's `packedFillQ8`
   runs at small M where the gap does not open. Revisit only with a profile showing the
   a-re-read is the dominant term, or as part of the §2.12-roadmap 3-level Goto GEMM.
6. **`dequantRowInt8` (K=768) — marginal-FMA issue-width probe run for real —
   ✅ DONE, NOT issue-limited on either box.** `docs/internal/priors-microgpt-c.md`
   §1 proposed injecting independent dead FMAs into a hot loop and comparing the
   marginal ns/FMA cost against the same loop's cost measured alone; a match means
   the kernel already occupied those issue slots (issue-limited, the `dotNEON2x8`
   story above), a gap means idle slots exist. Built as
   `linalg/fma_issue_probe_test.go`'s `TestFMAIssueProbe`, run on both boxes (best
   of 3, least-squares slope over N∈{0,8,16,32,64}, reproduced twice each):
   `apple-m1pro` stacked/alone ratio **0.94–0.97**, `nvidia-rtx2070s`'s Ryzen host
   (AVX2) **0.79–0.82** — both comfortably below 1.0, so **not issue-limited on
   either architecture**, even though the exact ratio differs between them (the
   AVX2 box shows more slack, not less — the opposite of what a naive read of
   priors-microgpt-c.md §2's "amd64 has fewer registers, less headroom" caution
   might suggest; the *qualitative verdict* transferred fine even though the
   *quantitative ratio* didn't, which is the distinction §2 is actually about).
   Implication: `dequantRowInt8` has idle issue slots on both boxes — it is
   waiting on something else (memory is the obvious suspect, given the kernel is a
   load/sign-extend/convert/multiply/store chain), not issue-width bound, so a
   scheduling/unrolling change here would have nothing to win against.
   **Confirmed by a later negative:** routing `q8Span`'s scalar int8→f32 widen
   through this kernel measured flat at the decode LM-head shape (6.79-6.85 →
   6.83-6.87 ms/op, `apple-m1pro`) — exactly what "not issue-limited" predicts.
   `perf-dead-ends.md` §8.10. No load
   profile currently justifies chasing the memory side further at this kernel's
   real call frequency; revisit only if a profile flags it as a real hot path.
> **STATUS CORRECTION for items 7-14 (audit M-07, fixed 2026-09-10).** These items
> read as landed wins, and for a long time the SHIPPED build ran none of them. Two
> different kernel families have to be kept apart to see why:
>
> - The **`simd`-package** kernels these items describe (`linalg/exp_simd.go`) are
>   Experimental tier, behind `GOEXPERIMENT=simd`. They are NOT in a default build
>   and never were — aikit is a library and cannot require that flag of importers
>   (see `docs/task-archsimd-eval.md`). The ratios below are real and still apply
>   to that build.
> - The **hand-written NEON/AVX2 contract** kernels (`exp_neon_arm64.s`,
>   `exp_avx2_amd64.s`) ARE in every build, behind the `*ContractInto` API.
>
> `encoder/` and `vision/` called the `*Into` family, which resolves to the scalar
> loop off `GOEXPERIMENT=simd` — so every softmax, SiLU, GELU and GELU-tanh in a
> shipped build was scalar, while this document described them as accelerated.
> They were routed to `*ContractInto` on 2026-09-10 (encoder -15.9%, SigLIP tower
> -28.7 to -42.7%). The default build now gets the hand-written kernels; the
> numbers in items 7-14 remain `simd`-package numbers and should be quoted as such.

7. **`SoftmaxRowInto` vectorized via Go 1.27's `simd` package — ✅ DONE
   (item 13, "SIMD expF32"), Experimental tier, `linalg/exp_simd.go`.**
   **Read this framing before quoting a number from this item — it has been a
   point of confusion once already:** every ratio below compares two ways of
   running the SAME math on the SAME CPU core — today's scalar Go arithmetic
   vs. Go 1.27's `simd` package compiling to vector CPU instructions (NEON on
   arm64, AVX2 on amd64). **It has nothing to do with this repo's GPU
   (CUDA/Metal) kernels** — those are `gpu/*`, a completely separate code
   path measured in `gpu`'s own docs. If this item's numbers ever make it
   into a release note, state that explicitly, the way this entry does.

   Landed after validating an uncompiled prototype
   (`~/tmcode/go127-simd-audit`, 2026-08-20 — read the go1.27.0 `src/simd`
   source directly since the authoring container had no 1.27 toolchain) by
   actually compiling and benchmarking it on both boxes before touching
   `linalg`. Measured (production `BenchmarkSoftmaxRow_vs_scalar`, same
   function both builds, only the build tag differs):

   | box | width | scalar (today) | SIMD | speedup |
   |---|---|--:|--:|--:|
   | `apple-m1pro` (NEON) | 128-bit (native) | ~5.2-5.3 ns/elem | ~2.08-2.10 ns/elem | **~2.5x** |
   | `nvidia-rtx2070s` (AVX2) | 128-bit (default) | ~6.5-6.8 ns/elem | ~2.06-2.2 ns/elem | **~3.0-3.2x** |
   | `nvidia-rtx2070s` (AVX2) | 256-bit (opt-in, `GODEBUG=simd='+256'`) | ~4.7-4.9 ns/elem | ~0.56-0.68 ns/elem (exp only, isolated) | **~6.9-8.5x** |

   Go 1.27's `simd` package defaults conservatively to 128-bit even on AVX2
   hardware; the wider width needs an explicit runtime opt-in past a safety
   check (`GODEBUG=simd='+256'`) — correctness held there too, but a library
   can't force this on its consumers unilaterally, so it stays a documented
   knob rather than a default. Scope: only `SoftmaxRowInto` (real callers:
   `encoder`, `vision`) — `ExpF32Into` has zero production callers as of this
   writing and was deliberately NOT vectorized, since doing so correctly
   would mean replicating `ExpF32`'s NaN/overflow/underflow guards via SIMD
   masks for a function nobody calls; the validated prototype and this
   landing both use `expF32Core`'s narrower "already-bounded" contract,
   which is exactly `SoftmaxRowInto`'s real shape.

   NOT bit-identical to the non-experimental build (the vector exp differs
   by up to 1 ULP — FMA contraction; `TestExpF32CoreVec_matchesScalarULP`
   gates the bound) — gated behind `GOEXPERIMENT=simd`, off by default, so
   the default build is byte-for-byte what shipped before this landed
   (verified: full `linalg`/`encoder`/`vision` suites pass unchanged).
   Correctness verified on both boxes, both real hardware and forced
   emulation (`GODEBUG=simd=0`, runs on any box regardless of ISA) —
   `encoder`'s and `vision`'s golden/cosine tests also pass under
   `GOEXPERIMENT=simd`, confirming the ≤1 ULP shift doesn't reach them. CI
   coverage: a dedicated `simd` job (`.github/workflows/ci.yml`), both
   arm64 and amd64 runners, since this is the ONLY place the experimental
   path gets exercised — nothing else needed updating (`tools/gate`,
   `consumergate`, the release gates all operate on the module graph or the
   default build, neither of which this touches).

   Next: `A3`-`A6` siblings — `SiLUF32` done (item 10); `GELUF32`, `TanhF32`,
   `GELUTanhF32` not started — and goinfer's parity ladder
   (`queue-performance.md` items this unblocks for adoption).
8. **RoPE rotation vectorized via Go 1.27's `simd` package — ✅ DONE, both
   sites, Experimental tier.** A follow-up sweep of the rest of the
   codebase (beyond item 7's `linalg/exp.go` scope) for elementwise math
   the original audit missed found aikit's own RoPE (two independent
   implementations, both NeoX rotate_half, neither transcendental — pure
   `x*cos - y*sin` / `y*cos + x*sin`, so unlike item 7 there is no new
   minimax polynomial involved, just vectorizing arithmetic that already
   existed): `vision/qwen_encoder.go`'s `applyRotaryVision` (Qwen2-VL
   vision tower, own comment cites "~8k patches × 16 heads × 32 blocks"
   per image) and `encoder/rope.go`'s `rotateHalfInto` (text encoders,
   called per attention layer). Landed as
   `vision/rope_simd.go`/`rope_scalar.go` and
   `encoder/rope_simd.go`/`rope_scalar.go`, same build-tag dispatch shape
   as item 7.

   Measured (`BenchmarkApplyRotaryVision`/`BenchmarkRotateHalfInto`, same
   function both builds):

   | box | kernel | scalar | SIMD | speedup |
   |---|---|--:|--:|--:|
   | `apple-m1pro` | applyRotaryVision (headDim=128) | 0.534 ns/elem | 0.284 ns/elem | ~1.9x |
   | `apple-m1pro` | rotateHalfInto (half=32) | 0.401 ns/elem | 0.267 ns/elem | ~1.5x |
   | `nvidia-rtx2070s` | applyRotaryVision | 0.603 ns/elem | 0.336 ns/elem | ~1.8x |
   | `nvidia-rtx2070s` | rotateHalfInto | 0.532 ns/elem | 0.334 ns/elem | ~1.6x |

   Smaller than item 7's ~2.5-3.2x — these are tiny, cheap-per-element
   calls (no polynomial, just a handful of multiply/add/subtract), so
   fixed per-call overhead eats a bigger share of the win. Still real on
   both boxes.

   **Accuracy note, worth stating precisely because it differs from item
   7**: this is pure `Mul`/`Sub`/`Add` — no `MulAdd`, so no FMA
   contraction is *requested*. Measured anyway rather than assumed
   bit-identical (`TestApplyRotaryVision_matchesScalar`,
   `TestRotateHalfInto_matchesScalar`): **bit-identical (0 diff) on
   `nvidia-rtx2070s`**, but **~2.4e-7 max abs diff (~2 ULP-class) on
   `apple-m1pro`** — Go's arm64 scalar compiler auto-fuses `a*b - c*d`
   shapes into a real hardware FMA where amd64's does not (same asymmetry
   item 7's doc noted for `p*r+c`), so the scalar REFERENCE itself already
   differs by architecture; the SIMD build's divergence from IT differs
   correspondingly. `encoder`/`vision` golden and cosine-parity tests pass
   unchanged under `GOEXPERIMENT=simd` on both boxes.

   **Two related candidates from the same sweep, ruled out — not a
   priority call, a hard API gap:** `embed/model.go`'s `encodeIDs`
   (Model2Vec weighted-mean pooling, "77.8% of an index run") and
   `embed/pool.go`'s `L2Normalize` both carry an explicit, tested
   precision contract — sum-of-squares/weighted-sum accumulates in
   float64, each float32 element widened before the multiply-accumulate,
   narrowed to float32 only at the very end ("accumulating in float32
   silently drifts cosine below the 1−1e-5 parity bar... do not
   'optimize' it away," `embed/model.go`). **Go 1.27's `simd` package has
   no float32↔float64 conversion at all** — not even a widen — so this
   contract cannot be expressed with it, full stop. Not attempted; would
   need either a different technique entirely or waiting for a future Go
   release.

9. **SPLADE's `log1p` pooling — ✅ DONE, a new kernel, Experimental
   tier.** The fourth candidate from item 8's sweep, and genuinely
   different scope from items 7/8: `encoder/splade.go`'s pooling applies
   `float32(math.Log1p(float64(x)))` once per vocab entry post-max
   (perf-campaign item 2, already V=30522 calls, down from millions).
   Unlike items 7/8, aikit had no existing `Log1pF32` to vectorize, and
   Go 1.27's `simd` package ships zero transcendentals — this meant
   designing a new float32 kernel, not vectorizing an existing one.

   **Sourced from Cephes' verified single-precision `logf`** (Moshier,
   `single/logf.c`), not invented: small x (< 2^-12) uses
   `log1p(x) ≈ x - 0.5x²` directly (the dropped x³/3 term is empirically
   below float32 precision there); larger x computes `u = 1+x` (safe —
   x is never tiny in this branch, so no `1+x` cancellation), decomposes
   u's IEEE-754 bits into a frexp-equivalent mantissa/exponent, reduces
   into Cephes' exact domain (threshold `sqrt(2)/2`), and evaluates its
   verified 9-coefficient polynomial. Cross-checked before writing any
   code: the reduction bounds independently match Go's own
   `src/math/log1p.go` (`Sqrt2M1`/`Sqrt2HalfM1` = Cephes' `SQRTHF`
   exactly) — two independent sources agreeing on the same constants.
   Validated with a throwaway sweep script *before* touching the repo:
   max absolute error **2.97e-7** vs `math.Log1p` over x ∈ [0, 1e10]
   (`TestLog1pF32Core_matchesMathLog1p`, bound set at 1e-6 with headroom
   — comparable to `GELUF32`'s existing 1e-6 absolute bound). The vector
   kernel (`TestLog1pF32CoreVec_matchesScalar`) came back **bit-identical
   (0 diff)** to the scalar form of the same algorithm on `apple-m1pro`
   — unlike items 7/8's polynomial, this one's `p = p*m + c` reassignment
   shape apparently doesn't trigger arm64's scalar auto-fusion.

   `pooled[v]` is seeded at 0 and only ever raised by `max`, so it is
   never negative, and `log1pF32Core(0) == 0` exactly — the SIMD kernel
   applies unconditionally to every lane (`TestLog1pPoolInto_zeroIsIdentity`),
   no per-element mask needed for the scalar build's `x > 0` skip, which
   was always a call-count optimization, not a correctness requirement.
   `TestSPLADE_parity` (real cosine-vs-Python comparison) stays at
   **1.000000 unchanged** under `GOEXPERIMENT=simd` — the ~3e-7 error
   doesn't move it at all.

   Measured (`BenchmarkLog1pPoolInto`, V=30522, ~15% positive density):
   `apple-m1pro` 2.193 → 1.595 ns/elem (**~1.37x**), `nvidia-rtx2070s`
   3.354 → 2.323 ns/elem (**~1.44x**) — smaller than items 7/8 on both
   boxes because the vector kernel computes BOTH branches
   unconditionally for every lane and mask-selects, paying the full
   large-branch cost (bit manipulation + 9-term polynomial) even for the
   ~85% of lanes that are 0 and would have cost nothing in the scalar
   build's `x > 0` skip. Real on both boxes, but the most modest win of
   the three landed kernels — reported honestly rather than rounded up.
   Also bit-identical vector-vs-scalar on `nvidia-rtx2070s`, matching
   `apple-m1pro` (not the arch-dependent split items 7/8 measured).

10. **`SiLUInto` vectorized via Go 1.27's `simd` package — ✅ DONE, Experimental
    tier, `linalg/exp_simd.go`.** First of the `A3`-`A6` siblings item 7 left
    "next, not started" (`docs/prompts/simd-elementwise-autoresearch.md`'s T1,
    round 1) — chosen first because, unlike GELU/Erf/Tanh's two-branch
    cancellation shape, SiLU's only extra work is the guards, and it already
    has a real caller (`encoder/linalg.go`'s `silu`) that justifies building
    them.

    **The guards ARE the work.** `x/(1+e^-x)` feeds exp an UNBOUNDED
    argument — unlike item 7's `SoftmaxRowInto`, whose domain after
    subtracting the row max is always `x <= 0`, so `expF32CoreVec` could
    stay narrow and skip `ExpF32`'s overflow/NaN guards (that item's own
    entry says so explicitly: "`ExpF32Into` has zero production callers...
    deliberately NOT vectorized"). SiLU is the caller that changes that
    calculus. Two things had to be built, both new:
    - `expF32Vec` — the full vector `ExpF32`, wrapping `expF32CoreVec` with
      overflow (→ `+Inf`, via `IfElse`) and NaN (→ NaN, via the `x != x`
      IEEE identity, also `IfElse`) — the two-branch compute-both-and-select
      pattern this file already uses for Erf/Tanh, just for guards instead
      of algorithm branches.
    - `expF32CoreVec` itself needed a real fix, not just a wrapper: its
      e>=255 two-step scale (the boundary correction scalar `expF32Core` has
      for when `k` reaches 128 while the true result is still finite — `2^k`
      built in one step would encode `+Inf` and poison a finite answer) was
      never replicated, because softmax's `x <= 0` domain can never reach
      it. SiLU's `e^-x` does reach it (`x` near `-88`). Extended in place
      (same function, same existing `TestExpF32CoreVec_matchesScalarULP`
      gate, which never exercised the new branch since it's still
      unreachable for `x <= 0` — fresh coverage added specifically for the
      newly-reachable boundary: `TestExpF32Vec_matchesScalarULP`).

    SiLU's own saturating ends (per `SiLUF32`'s doc comment) fall out of
    `expF32Vec`'s guards with no additional branch: very negative `x` makes
    `e^-x = +Inf`, and IEEE division gives `x/(1+Inf)` a signed zero; very
    positive `x` flushes `e^-x` to 0 (already handled) and the result is
    exactly `x`.

    Measured (`BenchmarkSiLU_vs_scalar`, same `SiLUInto`, only the build tag
    differs — compared against the CURRENT shipped scalar path, not the
    `math.Exp` strawman the benchmark also carries for scale):

    | box | scalar (today) | SIMD | speedup |
    |---|--:|--:|--:|
    | `apple-m1pro` (NEON) | 3.86 ns/elem | 1.34 ns/elem | **~2.9x** |
    | `nvidia-rtx2070s` (AVX2, 128-bit default) | 7.48 ns/elem | 2.61 ns/elem | **~2.86x** |

    Both boxes land within 2% of each other — unusually tight agreement for
    this doc's SIMD entries, likely because the two new guard branches
    (`IfElse`-based, not a polynomial) cost about the same fraction of the
    kernel on both ISAs. Up to 2 ULP vector-vs-scalar drift
    (`TestSiLUIntoRaw_matchesScalar`, within `SiLUF32`'s own 4 ULP contract)
    — NOT bit-identical to the non-experimental build, same class of
    difference as items 7-9. Full gate green on both boxes: accuracy/ULP
    tests, `encoder`+`vision` golden/cosine suites under
    `GOEXPERIMENT=simd`, the `GODEBUG=simd=0` emulation leg, `-race`, and
    the default (non-experimental) build verified byte-for-byte unchanged
    (full `linalg` suite passes with zero diff).

    Next: `GELUF32`/`ErfF32` and `TanhF32`/`GELUTanhF32` (T1's remaining two
    targets — both two-branch cancellation kernels, a different shape from
    SiLU's guards-only case) — autoresearch loop round 2.

11. **`GELUInto`/`ErfF32` vectorized via Go 1.27's `simd` package — ✅ DONE,
    Experimental tier, `linalg/exp_simd.go`.** Second of the `A3`-`A6`
    siblings (autoresearch round 2), and a genuinely different shape from
    item 10's SiLU: Erf is a TWO-BRANCH kernel (series for `|x|<1`, no
    cancellation; the A&S 7.1.26 tail for `|x|>=1`, stable because
    `1-(small)` doesn't cancel there), so the vector form computes BOTH
    branches unconditionally and mask-selects with `IfElse` — exactly the
    pattern this file's SiLU entry named as the alternative shape, now
    built.

    New `erfVec`, its own `erfSIMDConsts` (kept separate from
    `expSIMDConsts` — Erf's ~20 extra broadcasts have no reason to ride
    softmax's or SiLU's hot path). The tail branch's `exp(-x²)` reuses the
    NARROW `expF32CoreVec` (not item 10's full-range `expF32Vec`): for the
    `|x|` in `[1,4]` the tail branch ever runs at (`|x|>4` saturates to ±1
    separately, before reaching it), `-x²` is always in `[-16,-1]` —
    comfortably inside `expF32CoreVec`'s validated domain, no overflow risk,
    same reasoning softmax's own narrow reuse already established. NaN is
    NOT specially guarded here (unlike item 10's guard for SiLU's real,
    NaN-reachable caller): GELU feeds on a forward pass's own activations,
    no production input has ever been NaN, and the existing scalar `ErfF32`
    has no stated or tested NaN contract to preserve — this vectorizes the
    domain the scalar function and its real callers actually see, not a
    hypothetical wider one.

    Measured (`BenchmarkGELU_vs_mathErf`, same `GELUInto`, only the build
    tag differs — the CURRENT shipped scalar path, not the `math.Erf`
    strawman the benchmark also carries for scale):

    | box | scalar (today) | SIMD | speedup |
    |---|--:|--:|--:|
    | `apple-m1pro` (NEON) | 12.97 ns/elem | 2.50 ns/elem | **~5.2x** |
    | `nvidia-rtx2070s` (AVX2, 128-bit default) | 16.64 ns/elem | 3.92 ns/elem | **~4.25x** |

    The biggest speedup of any item in this doc so far — consistent with
    the two-branch premise: the scalar kernel already pays for one branch's
    worth of work per call, but the vector kernel pays for BOTH branches on
    every lane regardless of which one a given element "needs", and the
    branches here (an 11-term polynomial vs. a division-heavy 5-term one
    plus an exp call) are each substantial, so lane-parallelism buys more
    than it did for SiLU's single-branch-plus-guards shape. Up to 2.4e-07
    max absolute vector-vs-scalar drift (`TestErfVec_matchesScalar`,
    `TestGELUIntoRaw_matchesScalar` — both within `GELUF32`'s own 1e-6
    absolute contract) — NOT bit-identical to the non-experimental build,
    same class of difference as items 7-10. Full gate green on both boxes:
    accuracy/ULP-class tests, `encoder`+`vision` golden/cosine suites under
    `GOEXPERIMENT=simd`, the `GODEBUG=simd=0` emulation leg, `-race`, and
    the default (non-experimental) build verified byte-for-byte unchanged.

    Next: `TanhF32`/`GELUTanhF32` (T1's last target, same two-branch
    cancellation shape as Erf) — autoresearch loop round 3.

12. **`TanhInto`/`GELUTanhInto` vectorized via Go 1.27's `simd` package — ✅
    DONE, Experimental tier, `linalg/exp_simd.go`. T1 (the `A3`-`A6`
    siblings) is now COMPLETE.** Third and last of the round-3 targets, same
    two-branch shape as item 11's Erf: Cephes' minimax polynomial for
    `|x|<0.625` (no cancellation there), the exponential form
    `1-2/(e^2x+1)` for `|x|>=0.625` (stable — subtracts at most 0.445 from
    1). New `tanhVec`, its own `tanhSIMDConsts`. The exponential branch's
    `exp(2·|x|)` again reuses the NARROW `expF32CoreVec`: `|x|` is bounded
    to `[0.625,9]` in that branch (`|x|>9` saturates separately, same
    saturating-tail shape as Erf's `|x|>4`), so `2·|x| ∈ [1.25,18]` never
    approaches the overflow/underflow boundaries — the third kernel in a
    row to use this reuse, after softmax (item 7) and Erf's tail (item 11).
    `GELUTanhInto` (the actual SigLIP/Gemma-3-vision-tower activation
    caller) is built directly on `tanhVec` with no guard work of its own,
    same relationship item 10's SiLU has to `expF32Vec`.

    Both `TanhInto` and `GELUTanhInto` have real callers
    (`encoder/crossencoder.go`'s pooling for the former,
    `encoder/bert.go`'s tanh-GELU chunking for the latter) — checked before
    building, per this doc's own item-7 precedent of only vectorizing
    functions something actually calls.

    Measured (`BenchmarkTanh_vs_scalar`/`BenchmarkGELUTanh_vs_scalar`, same
    functions both builds, only the build tag differs):

    | box | kernel | scalar (today) | SIMD | speedup |
    |---|---|--:|--:|--:|
    | `apple-m1pro` | TanhInto | 9.97 ns/elem | 1.94 ns/elem | **~5.1x** |
    | `apple-m1pro` | GELUTanhInto | 15.03 ns/elem | 2.68 ns/elem | **~5.6x** |
    | `nvidia-rtx2070s` | TanhInto | 12.44 ns/elem | 3.45 ns/elem | **~3.6x** |
    | `nvidia-rtx2070s` | GELUTanhInto | 17.22 ns/elem | 4.02 ns/elem | **~4.28x** |

    Same two-branch-pays-for-both-lanes premise as item 11, and the numbers
    confirm it again: large wins on both boxes, `apple-m1pro` consistently
    ahead of `nvidia-rtx2070s` for this whole two-branch family (items
    11-12), unlike item 10's SiLU where the two boxes landed within 2% of
    each other. Up to 4 ULP / 2.38e-07 abs vector-vs-scalar drift
    (`TestTanhVec_matchesScalar`, `TestGELUTanhIntoRaw_matchesScalar` —
    both within the scalar kernels' own contracts). Full gate green on both
    boxes: accuracy/ULP-class tests, `encoder`+`vision` golden/cosine
    suites under `GOEXPERIMENT=simd`, the `GODEBUG=simd=0` emulation leg,
    `-race`, and the default (non-experimental) build verified
    byte-for-byte unchanged.

    **T1 is now fully landed** (items 10-12: SiLU, GELU/Erf, Tanh/GELUTanh
    — all four `A3`-`A6` siblings item 7 named). Next per
    `docs/prompts/simd-elementwise-autoresearch.md`'s own ranking: T2, the
    softmax-scale fusion dead-ends §4.4 reopens now that item 7's SIMD
    softmax makes the scale pass a bigger share of the kernel.

13. **Softmax-scale fusion — ✅ DONE, Experimental tier,
    `linalg/exp_simd.go`.** T2, and dead-ends §4.4's own condition for
    reopening it ("revisit after campaign #13 lands SIMD `expF32` — then it
    becomes ~20% of the softmax instead of 2%") is exactly what items 7-12
    did. §4.4 originally measured the fusion worth nothing (16.0 vs
    16.0 ns/elem at L=80) because scalar `math.Exp` swamped the ~2% the
    separate `scores[i] *= scale` pass cost — that math hasn't changed for
    the DEFAULT build, only for the experiment, so this stays scoped there.

    New `linalg.SoftmaxRowScaledInto(dst, src, scale)` — `softmax(scale·src)`
    in one call. scale MUST be `> 0` (attention's `1/sqrt(headDim)` always
    is): that's what lets the row max be computed on the UNSCALED row (an
    identical max-scan to the unfused kernel) and multiplied by `scale`
    exactly once, rather than needing a max-scan over pre-scaled values —
    `max(scale·x) == scale·max(x)` for `scale > 0`, and that one multiply is
    the EXACT SAME float32 operation whether performed as part of a
    separate full-array pass first or once on the single max value after
    scanning. Same argument for `scaled[i] == src[i]*scale`: the same
    single multiply, same operands, same rounding, regardless of when it
    runs. That's what makes the fusion **provably bit-identical**, not
    merely close — verified directly
    (`TestSoftmaxRowScaledInto_bitIdenticalToTwoPass`,
    `TestSoftmaxRowScaledIntoRaw_tail`,
    `encoder`'s `TestSoftmaxRowsScaled_bitIdentical`), not just argued.

    Default build: still two passes internally (`softmaxRowScaledIntoRaw`
    in `exp_scalar.go` scales, then calls the existing
    `softmaxRowIntoRaw`) — matching §4.4's own finding that fusing them
    isn't worth it at scalar speeds, so nothing there was worth changing.
    SIMD build: the `src[i] *= scale` a caller used to run as its own
    separate O(L²) pass is folded directly into the SAME per-lane pass that
    already computes the exponential (`src[i]*scale - scaledMax`, vectorized)
    — three passes instead of four, eliminating the separate multiply pass
    entirely rather than merely speeding it up.

    Encoder side: all four real call sites that used to do
    `for i { scores[i] *= scale }` then `softmaxRows(...)` —
    `encoder/attention.go`, `encoder/attention_batch.go`, and both of
    `encoder/forward_q8.go`'s (single + batched) — now call a new
    `softmaxRowsScaled(scores, scale, rows, cols)` (`encoder/parallel.go`,
    same row-parallel-split shape as `softmaxRows`) instead. The unscaled
    `softmaxRows`/`softmaxRow` are UNCHANGED and kept (no remaining
    production caller, but real existing test coverage
    (`TestSoftmaxRows_bitIdentical`) — left alone rather than deleted, and
    `softmaxRowsScaled` got the same parallel-split correctness gate
    (`TestSoftmaxRowsScaled_bitIdentical`) rather than trusting the shared
    `parallelRows` machinery by inference.

    Measured (`BenchmarkSoftmaxRowScaled_vs_twoPass`, the actual two-pass
    sequence a caller used to run vs. the fused call, at the two shapes
    §4.4 named):

    | box | build | L=80 | L=691 |
    |---|---|--:|--:|
    | `apple-m1pro` | SIMD | 2.92→2.38 ns/elem (**~18.5%**) | 2.88→2.45 ns/elem (**~15%**) |
    | `apple-m1pro` | default | 5.24→4.92 ns/elem (noise) | 5.61→5.51 ns/elem (noise) |
    | `nvidia-rtx2070s` | SIMD | 3.66→3.09 ns/elem (**~15.3%**) | 3.57→2.95 ns/elem (**~17.4%**) |
    | `nvidia-rtx2070s` | default | 7.20→6.85 ns/elem (noise) | 7.08→6.70 ns/elem (noise) |

    A real, reproducible ~15-19% win under `GOEXPERIMENT=simd` on both
    boxes — smaller than items 10-12's multi-x kernel wins (this eliminates
    one O(L²) pass out of softmax's four, not a whole transcendental), but
    it lands almost exactly where §4.4's own prediction put it ("~20% of
    the softmax"), and it's a smaller, more surgical class of change: no
    new transcendental kernel, just removing a pass whose separate
    existence stopped being justified once the pass it fed got cheap. The
    default build shows only noise-level movement (<6%, inside
    measuring-performance's own "treat as unmeasured" band) — expected and
    correct, since it isn't actually fused there. Full gate green on both
    boxes: bit-identity tests (not just accuracy bounds — this technique's
    whole premise is exactness), `encoder`+`vision` golden/cosine suites
    under `GOEXPERIMENT=simd`, the `GODEBUG=simd=0` emulation leg, `-race`,
    and the default build's full test suite (`linalg`+`encoder`) verified
    unchanged.

    Next per `docs/prompts/simd-elementwise-autoresearch.md`: re-profile
    the L=690 and L=80 forwards now that T1+T2 have both landed — the
    doc's own stop condition triggers here if the elementwise layer's share
    has fallen under ~2-3% of the forward.

14. **Wiring fix: `encoder`'s real hot paths never called the batched
    kernels items 10-12 vectorized — ✅ FOUND AND FIXED, correctness-only,
    no new kernel.** Found while re-profiling for T2's stop-condition
    check (autoresearch loop, immediately after T2): `linalg.SiLUInto`/
    `GELUInto`/`GELUTanhInto` DO have real production callers — but they
    were `vision/qwen_encoder.go` and `vision/encoder.go` (the SigLIP/
    Qwen2-VL towers), NOT `encoder`'s main text-forward path. `encoder`'s
    own biggest activation call sites — `mlp.go`'s `swigluMLP` and
    `swigluMLPQ8` (`val[i] = v * silu(gate[i])`), `bert.go`'s `gelu`/
    `geluTanh` (chunked per-element loops), and `gte.go`'s GeGLU (the
    `~27% of GTE.Encode at L=690` hotspot item 8's own doc cites) — all
    called the SCALAR single-element `SiLUF32`/`GELUF32`/`GELUTanhF32`
    directly, never the batched `Into` functions. **Items 10-12's landed
    SIMD kernels were real, tested, and measured — but genuinely
    unreachable from `encoder`'s own main forward pass until this fix.**

    A `cpu-acceleration.md` profile (`go tool pprof -top`,
    `BenchmarkEncode_singleLong`, `apple-m1pro`) before this fix confirms
    it directly: zero samples in any `*Vec`/`*IntoRaw` SIMD symbol
    anywhere in the trace — only scalar `expF32Core`/`ExpF32`/`SiLUF32`.

    Fixed by rewiring each site to call the batched function on its
    existing chunk/row slice (in place — `GELUInto(x[lo:hi], x[lo:hi])`
    etc.) instead of a per-element scalar loop, keeping every existing
    core-level `parallelRows` split exactly as it was (SIMD now layers
    UNDER the existing multi-core parallelism, not instead of it):
    `bert.go`'s `gelu`/`geluTanh`, `mlp.go`'s `swigluMLP`, `forward_q8.go`'s
    `swigluMLPQ8`, `gte.go`'s GeGLU loop. `geluScalar` (bert.go) had zero
    callers left anywhere (production or test) after the fix and was
    deleted; `silu`/`softmaxRows`(unscaled) were left in place — both have
    real, independent test coverage of their own even though `silu` has no
    remaining production caller either.

    Re-profiling after the fix (same `BenchmarkEncode_singleLong` on
    `apple-m1pro`, plus `BenchmarkGTEEncode/L512` for the GeGLU
    architecture) now shows the SIMD symbols present and load-bearing
    (`siluIntoRaw@simd128`, `softmaxRowScaledIntoRaw@simd128`,
    `geluIntoRaw@simd128`, `erfVec@simd128`), with the matmul kernels
    (`dotNEON2x8`/`blockedFill`) still dominant at 54-69% — the
    elementwise layer's combined share (SiLU/GELU + the T2 softmax-scale
    fusion) landed at **~1.2-1.9% of the forward on both the SwiGLU-model
    and GeGLU (GTE) architectures** — under the autoresearch doc's own
    2-3% stop threshold. Full gate green on both boxes: the default build
    verified bit-identical (existing golden/cosine suites, unchanged), the
    `GOEXPERIMENT=simd` build's `encoder`+`vision` goldens pass, the
    `GODEBUG=simd=0` emulation leg, and `-race`.

    **This closes the autoresearch loop's T1+T2 stop condition.** Not
    because the technique stopped working — because it worked well enough,
    once actually wired up, that there is no longer enough elementwise
    share left to chase with T3-T5. See
    `docs/prompts/simd-elementwise-autoresearch.md`'s STATUS block for the
    stop record.

15. **Fused attention tile at prompt-prefill shapes — ✅ DONE 2026-12-08,
    bit-identical; the schedule is portable, the three kernels are arm64.**
    goinfer's f32 prefill attention calls `attn.AttendTileFused` once per
    (head, query tile) with a serial `MatmulBT`. An audit of a prompt's time
    on an Apple M1 Pro (16 GB) put attention at 63% of a 3,900-token prefill
    of a 0.5B model, and the tile at 9-14 ns per visible score at head dim 64,
    where its two matmuls at their K=512 rate account for 3.4. Five causes,
    none of them the kernel's FMLA loop:

    - **`dotNEON2x8`'s epilogue ran in Go.** Per (a-row pair, 8 columns) call:
      store 16 four-lane accumulators, fold them with 48 scalar adds, finish
      the K%4 terms, add into dst. At K=64 that is 16 loop iterations against
      64 scalar loads and 48 dependent adds. `dotNEON2x8Fold`
      (`dot2x8_fold_arm64.s`) runs the whole strip of groups for a row pair
      and does the fold as a 4×4 transpose and three vector adds per row, the
      leftover terms as fused multiply-adds in k order, and the dst add as two
      vector adds: `((l0+l1)+l2)+l3`, then the leftovers, then `dst +=`, which
      is the Go loop's order exactly (`TestDot2x8Fold_matchesDot2x8ThenFold`;
      its break-it-first sees a pairwise fold on 186 of 228 cases and a
      rounded leftover product on 80). Serial `MatmulBT`, GMAC/s, old tree
      against new on 10 interleaved pairs:

      | shape (M·K·N) | before | after | |
      |---|---|---|---|
      | 512·64·512 (QKᵀ, hd 64) | 18.4 | 34.1 | 1.85× |
      | 32·96·512 (QKᵀ, hd 96) | 23.5 | 38.3 | 1.63× |
      | 32·128·512 (QKᵀ, hd 128) | 26.3 | 39.4 | 1.50× |
      | 32·512·64 (scores·V) | 36.6 | 41.8 | 1.14× |
      | 128·768·768 | 37.4 | 41.1 | 1.10× |
      | 128·770·768 (K%4 = 2) | 32.3 | 40.3 | 1.25× |
      | 8·1536·1536 | 29.0 | 31.6 | 1.09× |
      | 128·1024·1024 | 41.6 | 41.8 | 1.00× |
      | 128·3072·768 (packed path) | 33.8 | 33.8 | 1.00× |

      Every shape below K=1024 is faster on 9 or 10 of its 10 pairs; at
      K≥1024 the k-loop is the whole call and the two trees are level.

    - **Two of the softmax's four passes were scalar.** The exponential
      already replays `math.Exp` four lanes at a time (`softmaxExpNEON`).
      The score scale with its running max, and the max subtract, were Go
      loops; they are `fusedScaleMaxNEON` (widen to f64, multiply, narrow,
      `FMAXNM`) and `fusedSubNEON`. The scalar loop keeps the FIRST zero's
      sign when a segment's max is zero and a vector max does not, so
      `scaleMaxAcc64` rescans for it in that one case
      (`TestFusedScaleMax_matchesScalarLoop` sees the kernel's own answer
      differ on 24 zero-max rows).
    - **A causal tile paid for keys it masks.** A 512-key block is now cut to
      the widest upper bound of the rows being folded, rounded up to
      `fusedKeyAlign` = 16 so a kept column stays in the vector body and lane
      it was in. A dropped AV term is a zero score times a finite V. The cut
      block's V rows are copied side by side into `FusedAttnScratch.VPart`
      (the block-major layout is `[hd, 512]`, and a narrower block needs
      `[hd, n]`); a scratch without `VPart` keeps full-width blocks, to the
      same bits, and the kernel never allocates
      (`TestAttendTileFused_trimNeedsVPartAndNeverAllocates`). Break-it-first:
      an unaligned cut is caught on 37 of 64 trimmed gate cases
      (`TestAttendTileFused_gateSeesAnUnalignedTrim`). A trim is taken only
      when it drops at least `FusedAttnTrimMin` = 64 keys, so rows that see to
      within 64 keys of the last key are never trimmed and their scratch needs
      no `VPart`: decode's one row, a sweep of at most 64 rows
      (`TestAttendTileFused_noTrimNearTheLastKey`). The caller cannot get
      this by passing shorter tiles, because the kernel computed whole
      512-key blocks whatever its rows could see: goinfer's row-tile knob at
      32 or 64 measured within noise at 512 tokens.
    - **The score block was not resident.** The tile is the caller's (goinfer:
      537-1,024 rows), so the "resident" score block was 1-2 MB: written by
      QKᵀ, rewritten by the softmax and read again by scores·V out of L2.
      `attendTileFused` now folds `fusedRowTile` = 32 rows at a time whatever
      the tile's height: 64 KiB of scores, and `MatmulBT`'s own row block.
      Rows are independent and `MatmulBT` is M-invariant
      (`TestMatmulBT_MConsistent`), so the split cannot show in the bits
      (`TestAttendTileFused_rowSplitInvariant`).
    - **A serial `MatmulBT` allocated on every call.** The closure built for
      the column fan-out escaped to the heap even when the call ran on the
      caller's goroutine. Folding 32 rows at a time calls the matmul about 16
      times as often, and goinfer's heap statistics showed it: mallocs per
      3,900-token prefill went from 44 thousand to 379 thousand. `MatmulBT`
      and `Workspace.MatmulBT` now take the serial branch before the closure
      exists (`TestMatmulBT_serialPathAllocatesNothing`), and the same
      prefill makes 16 thousand.

    `BenchmarkAttendTileFused_prefill`, serial, ms per tile, old tree against
    new on 10 interleaved pairs, every shape faster on all 10 (`kt` rows at
    position `pos` of an `nk`-key prefix):

    | shape | before | after | |
    |---|---|---|---|
    | hd 64, nk 3,900, last 512 rows | 17.16 | 10.74 | 1.60× |
    | hd 64, nk 3,900, rows 2,304-2,815 | 12.98 | 7.57 | 1.71× |
    | hd 64, nk 2,048, first 1,024 rows | 7.55 | 3.20 | 2.36× |
    | hd 64, nk 512, all rows | 1.89 | 0.85 | 2.24× |
    | hd 128, nk 3,900, last 512 rows | 23.76 | 16.60 | 1.43× |
    | hd 128, nk 512, all rows | 2.77 | 1.35 | 2.05× |
    | hd 96, nk 512, all rows | 2.31 | 1.09 | 2.11× |

    **How much each cause weighs.** The benchmark's `f64exp-untiled` arm runs
    the new kernels on whole caller tiles with full-width blocks, so it
    isolates the schedule (the row fold and the trim together). Against it
    the shipped tile is 1.01× on a long prompt's last rows (10.84 → 10.74 ms),
    1.09× mid-prefix, 1.52× on a chunk's first 1,024 rows and 1.46× at a
    512-token prompt; 1.03× and 1.51× at head dim 128. So on this machine the
    trim is the schedule's gain and residency is worth a few percent (its L2
    holds a megabyte score block), and on a long prompt's late rows the
    kernels are the whole gain: by the matmul rates above, about half from
    the assembly fold and half from the two softmax kernels. Residency is
    worth more where L2 is small: on an AMD Ryzen 9 5900XT (512 KiB a core)
    the schedule alone, with no kernel change, is 1.14× on full blocks (below).

    Output bits are unchanged, old tree against new, over 288 fused cases and
    1,512 `MatmulBT` shapes on arm64 and on amd64, and against the frozen
    reference (`TestAttendTileFused_bitIdenticalToGoinferRef`, which now also
    runs tiles that end mid-prefix and tiles taller than one fold).
    `NewFusedAttnScratch` is sized by the fold, not the tile: 208 KiB at hd 64
    whatever `kt`, where a 537-row tile took 1.32 MiB.

    **What is left in the tile, and why it stays.** At hd 64 a score now costs
    5.8-6.4 ns: QKᵀ about 2.0, scores·V 1.6, the exponential 1.6, the rest
    0.6. The exponential is bound by its bit contract (f64 `math.Exp` replayed
    term for term, with a divide and a serial f64 sum); a fused f32 softmax
    would take about a fifth off the tile and would change every
    fast-attention output, which is the consumer's decision and not a
    cleanup. QKᵀ at K=64 runs at 34 GMAC/s against 41 at K=512; an
    outer-product kernel closes that and changes the lane order, so it
    changes the bits too (and is perf-dead-ends §2.1 for other reasons).

    **`AttendTileFusedContractExp` is now the slower entry on arm64.** It
    shares the tile's schedule and matmul and gained 1.25-1.90×, but its f32
    scale-and-max pass and its serial f64 sum are still scalar Go, so it runs
    behind `AttendTileFused` (13.98 against 10.74 ms on the long prompt's
    last rows, 1.07 against 0.85 ms at 512 keys). Its callers (goinfer's
    vision towers) chose it when it was the faster one; moving them changes
    their output bits, so it is their decision. On amd64 it is still 1-4%
    ahead.

    **amd64** takes the schedule (row fold, key-block trim) and the
    allocation fix, and keeps its own matmul kernel (`blockRows3x4`) and the
    scalar softmax passes. On an AMD Ryzen 9 5900XT, serial, old tree against
    new, all faster on 10 of 10 pairs:

    | shape | before | after | |
    |---|---|---|---|
    | hd 64, nk 3,900, last 512 rows | 16.73 | 14.73 | 1.14× |
    | hd 64, nk 3,900, rows 2,304-2,815 | 13.02 | 10.37 | 1.25× |
    | hd 64, nk 2,048, first 1,024 rows | 7.78 | 4.41 | 1.77× |
    | hd 64, nk 512, all rows | 2.04 | 1.19 | 1.72× |
    | hd 128, nk 3,900, last 512 rows | 21.36 | 18.92 | 1.13× |
    | hd 128, nk 512, all rows | 2.60 | 1.59 | 1.64× |
    | hd 96, nk 512, all rows | 2.35 | 1.39 | 1.69× |

    The short-K gap is there too and is not closed: its f32 matmul runs at
    13.5-16.1 GMAC/s at K=64 (19.7 at K=96, 26.1 at K=128) against 43-47 at
    K=512, the same per-group call and reduce cost that the arm64 fold
    removes. An AVX2 strip-fold kernel and AVX2 forms of the two softmax
    kernels were the open follow-up, and are follow-up 16.

16. **amd64 kernels for the fused tile's Go passes — ✅ DONE 2026-12-09,
    bit-identical; the tile is 1.34-1.46× faster on a Ryzen 9 5900XT and
    1.42-1.52× on an Intel Core i5-8257U.** The open follow-up of 15. On amd64 `MatmulBT`'s row
    triples go through `blockRows3x4`, which called `dotFMA3x4` once per four
    columns and finished each call in Go: store twelve sums, add each into
    dst. The tile's scale-and-max and subtract passes were scalar Go.

    **Priced first.** `BenchmarkAttendTileFused_prefill`, CPU profile, serial,
    on an Intel Core i5-8257U (4 cores, 16 GB), share of the tile's time:

    | shape | `dotFMA3x4` | `blockRows3x4`'s Go | scale-and-max | subtract | exponent |
    |---|---|---|---|---|---|
    | hd 64, nk 3,900, last 512 rows | 32.5% | 27.0% | 7.5% | 2.7% | 19.6% |
    | hd 64, nk 512, all rows | 28.8% | 23.2% | 9.5% | 3.2% | 20.1% |
    | hd 128, nk 3,900, last 512 rows | 43.8% | 18.0% | 7.2% | 1.0% | 17.7% |

    So 26-37% of the tile was in the three Go passes, and the per-group call
    and reduce inside `dotFMA3x4` come on top of that.

    **Built.**
    - `dotFMA3x4Fold` takes one row triple across a whole strip of 4-column
      groups: `dotFMA3x4`'s instruction sequence for each group, then the four
      sums of a row packed into one register and added to dst with one
      `VADDPS`, which is `dst[j] += sum` lane by lane. It takes spans that are
      a multiple of 4 only. A span with leftover terms adds them to each sum
      before dst takes it, and Go compiles that `sum += a*b` fused or unfused
      by `GOAMD64` level, so no one assembly tail matches both builds: that
      span keeps the `dotFMA3x4` loop. In the tile K is the head dim or a key
      block's width, and a trimmed or full block's width is a multiple of 16,
      so only the last block of a prefix whose length is not a multiple of 4
      takes the loop, and only for the rows a trim does not reach.
    - `fusedScaleMaxAVX2` and `fusedSubAVX2` are the AVX2 forms of the two
      arm64 softmax kernels, behind the same `scaleMaxBlocks`/`subBlocks`
      seam. The scale is `VCVTPS2PD`, `VMULPD`, `VCVTPD2PS`, never an FMA. The
      maximum is `VMAXPS` with the new values as its first source, which takes
      a new value only when it is greater, so a NaN is never the maximum; which
      of two zeros it keeps is settled by `scaleMaxAcc64`, as on arm64.
    - Tests: `TestDot3x4Fold_matchesDot3x4ThenAdd` (the kernel against
      `dotFMA3x4` and the Go add; break-it-first with a dot added in k order
      and with a stored sum), `TestBlockRows3x4_foldMatchesPerGroup` (the
      dispatcher against the loop it replaced, over spans with and without
      leftover terms and every column and row tail), and the two arm64 softmax
      oracles, whose zero-sign check now runs wherever a vector step does.
      Nine one-instruction mutations of the three kernels each fail a test.
      `TestAttendTileFused_gateSeesAnUnalignedTrim` no longer requires an
      unaligned trim to change a bit where `MatmulBT` runs its pure-Go kernel
      (the `aikit_noavx2` build), which adds a dot's terms in k order.

    **Rule, written before the timed run.** Whether the three kernels ship is
    the repository's four-condition rule for a bit-identical speed change:

    1. *Same bits.* One FNV-64a hash over `MatmulBT` on 2,287 shapes and one
       over 384 fused-tile cases (head dims 32-128, 1 to 3,900 keys, causal and
       windowed rows, with and without `VPart`) are the same from the tree this
       branches from and from this one, with AVX2 on and with `aikit_noavx2`,
       on the Intel laptop and on an AMD Ryzen 9 5900XT. goinfer's hash of the
       last-row prefill logits of two real checkpoints is the same with the
       aikit it pins and with this one, at `GOMAXPROCS` 12 and 32.
    2. *Memory not higher.* The kernels take no scratch and allocate nothing;
       goinfer's bytes allocated in a timed prefill are not higher in any cell.
    3. *Faster on at least 9 of 10 timed pairs.*
       `BenchmarkAttendTileFused_prefill/…/f64exp` on the Ryzen, serial, old
       tree against new, both test binaries from one toolchain, under the
       machine's exclusive timing lock: five rounds of old new new old at
       `-benchtime 2s`, so 10 matched pairs a shape, each pair one ratio. Every
       one of the seven shapes must win at least 9 of its 10.
    4. *It replaces code.* The strip kernel replaces the per-group call and Go
       add for every span it can match; the softmax kernels replace the Go
       loops' bodies and leave their tails.

    The consumer's number is goinfer's time to first token, same goinfer code,
    aikit at the commit this branches from against this branch, at
    `GOMAXPROCS=12` on the Ryzen: Qwen2.5-Coder 0.5B and 1.5B at 512 and 3,900
    tokens, four processes a cell (A K K A), five timed readings a process, 10
    pairs a cell. Attention is 37% and 21% of those models' prefill at 3,900
    tokens and 9% and 5% at 512, so a 512-token cell can gain a few percent at
    most. Each process starts and ends under goinfer's void rule (1-minute
    load average at most 8, no swap growth). Fixed N: one window, no early
    stop, no extension, a void cell run again once.

    | outcome | what follows |
    |---|---|
    | conditions 1-4 hold, and no goinfer cell's median is slower by more than 1% | the kernels ship; goinfer moves its pin, and its record says which cells show the gain on 9 of 10 pairs |
    | a hash differs | nothing ships |
    | a shape wins fewer than 9 of 10 | no kernel ships; the finding goes to `perf-dead-ends.md` |
    | conditions 1-4 hold and a goinfer cell's median is slower by more than 1% | parked: the maintainer decides |

    **Result: all four hold and no goinfer cell is slower, the first row.**
    The window ran once, 21:23 to 21:42 PST on 2026-12-09, under the Ryzen's
    exclusive timing lock: 36 of 36 processes valid, none void, the highest
    1-minute load average at a start 7.87 against the cap of 8.

    1. *Same bits:* both hashes are the same from the old tree and the new,
       with AVX2 on and with `aikit_noavx2`, on both machines. goinfer's hash
       of the last-row prefill logits is the same in 24 of 24 cases (three
       checkpoints, two prompts, 512 and 3,900 tokens, `GOMAXPROCS` 12 and 32).
    2. *Memory:* the benchmark allocates nothing per tile before and after.
       goinfer's bytes allocated per prefill have the same median in three
       cells and 474.50 against 474.65 MB in the fourth (the 1.5B at 3,900
       tokens), inside the 0.7 and 1.0 MB spreads of the two arms' ten readings.
    3. *Pairs:* 70 of 70, every shape 10 of 10.
    4. *Replaces code:* yes, with the leftover-term span kept as described.

    `BenchmarkAttendTileFused_prefill`, serial, the Ryzen 9 5900XT, the tree
    this branched from against the branch, median of 10 readings an arm:

    | shape | before (ms a tile) | after | before (ns a score) | after | | pairs faster |
    |---|---|---|---|---|---|---|
    | hd 64, nk 3,900, last 512 rows | 14.40 | 9.89 | 7.72 | 5.30 | 1.46× | 10 of 10 |
    | hd 64, nk 3,900, rows 2,304-2,815 | 10.15 | 6.97 | 7.74 | 5.32 | 1.45× | 10 of 10 |
    | hd 64, nk 2,048, first 1,024 rows | 4.29 | 2.95 | 8.17 | 5.62 | 1.45× | 10 of 10 |
    | hd 64, nk 512, all rows | 1.14 | 0.79 | 8.66 | 6.00 | 1.44× | 10 of 10 |
    | hd 128, nk 3,900, last 512 rows | 18.91 | 14.09 | 10.14 | 7.55 | 1.34× | 10 of 10 |
    | hd 128, nk 512, all rows | 1.55 | 1.16 | 11.83 | 8.80 | 1.34× | 10 of 10 |
    | hd 96, nk 512, all rows | 1.34 | 0.97 | 10.24 | 7.38 | 1.39× | 10 of 10 |

    The Intel laptop, outside the registered window (same commits, the same
    old new new old order, no timing lock, load average about 1): 11.93 → 7.84
    ns a score at hd 64 on a long prompt's last rows (1.52×), 13.48 → 8.99 at
    512 keys (1.50×), 15.79 → 11.14 at hd 128 (1.42×), 70 of 70 pairs.

    goinfer's time to first token on the Ryzen at `GOMAXPROCS=12`, the same
    goinfer code built against the two aikit trees, 10 pairs a cell:

    | model | prompt | before | after | | pairs faster |
    |---|---|---|---|---|---|
    | Qwen2.5-Coder-0.5B | 3,900 | 5.703 s | 5.135 s | 1.11× | 10 of 10 |
    | Qwen2.5-Coder-1.5B | 3,900 | 14.133 s | 13.380 s | 1.06× | 10 of 10 |
    | Qwen2.5-Coder-0.5B | 512 | 0.561 s | 0.560 s | 1.00× | 8 of 10 |
    | Qwen2.5-Coder-1.5B | 512 | 1.618 s | 1.609 s | 1.01× | 5 of 10 |

    The 512-token cells show no gain: attention is 5-9% of those prefills and
    a process-to-process spread of a few percent covers what a third off the
    tile is worth there. The window's logs and runner are in goinfer's
    measurement record `pf-avx2-fused-attn-kernels-2026-12-09`.

    **What is left in the tile on amd64.** On the Ryzen at hd 64 the strip
    kernel is now 51% of the tile and the exponent 32%; the 2 rows of a
    32-row fold that are not in a triple go through the single-row path
    (`accumRowRange`, `dotFMA8`), about 7% for 6% of the rows, so a
    single-row strip kernel has almost nothing to win. The exponent is bound
    by its bit contract, as on arm64.

    **`AttendTileFusedContractExp` is now the slower entry on amd64 too.** It
    takes the strip kernel through the same `MatmulBT` and gained 1.33-1.38×
    on the Intel laptop, but its own scale-and-max pass is still scalar Go:
    15.54 against 14.56 ms on a long prompt's last rows, 1.28 against 1.18 ms
    at 512 keys.

    **Found on the way, not changed.** Built with `GOAMD64=v3`,
    `TestAttendTileFused_rowSplitInvariant` fails at head dim 66 on the tree
    this branched from as well as on this one: the Go leftover-term loops of
    the row-triple path fuse their multiply-add at that level and the
    single-row path's do not, so `MatmulBT` is not M-invariant there for a K
    that is not a multiple of 4. The default `GOAMD64=v1` build, which CI
    runs, is not affected.

17. **amd64 int4 prefill tile on `VPMADDUBSW` — built, bit-identical; timing
    pending.** On amd64 the AVX2 W4A8 prefill tile (`w4a8TileRowsPanel`, and
    `w4a8Row4TileRowsPanel` on the row4 layout) widened every activation byte to
    int16 (`VPMOVSXBW` from memory) and ran two `VPMADDWD`, a `VPADDD`, the
    convert and the scale FMA per activation row and 32-weight group: seven
    vector uops, two of them shuffles. The matmuls are 57-89% of an x86 CPU
    prefill (goinfer's PF8d audit), and the audit priced a raw-nibble tile at no
    more than about 15% of a prefill, counted on paper.

    **Design.** `VPMADDUBSW` multiplies an unsigned byte by a signed byte and
    adds neighbours into int16 with signed saturation. The tile feeds it the
    activation as the unsigned operand (`a ^ 0x80`, that is a+128, 0..255) and
    the centred weight as the signed one (-8..7). A pair sum lies in
    [2·255·-8, 2·255·7] = [-4080, 3570], inside int16, so the saturation never
    acts (`TestU8Tile_noInt16Saturation` runs every operand pair). `VPMADDWD`
    against ones then adds the two int16 of each int32 lane. The lane then holds
    sum((a+128)·w) over four bytes; subtracting 128·sum(w) over the same four
    bytes, a per-lane correction the weight unpack computes once per panel pass,
    leaves sum(a·w) exactly. The int16 tile's lane i is
    w[2i]a[2i] + w[2i+1]a[2i+1] + w[16+2i]a[16+2i] + w[17+2i]a[17+2i], and the f32
    accumulators are reduced lane by lane, so a bit-identical result needs the
    same four products in the same lane: weights and activations are laid out in
    the order [2i, 2i+1, 16+2i, 17+2i] (word j next to word 8+j). The activation
    permute and offset run once per panel into a pooled per-worker scratch (at
    most `w4a8TilePanelBytes`), the weight unpack once per panel pass; the tile
    body is `VPMADDUBSW`, `VPMADDWD`, `VPSUBD`, `VCVTDQ2PS`, `VFMADD231PS` per
    row and group, five vector uops and no shuffle, then the int16 tile's
    reduce. It replaces `unpackW4A8RowI16AVX2`, `dotW4A8Tile4RowW16AVX2` and
    `unpackW4A8Row4QuadI16AVX2` outright.

    **Tests.** `TestDotW4A8Tile4RowU8_bitIdentical` holds the tile to four
    `dotW4A8FoldAVX2` calls over twelve group counts and four data modes
    (random, the extreme products, all-minimum, all-maximum), checks the
    unpacked scratch against a scalar decode, and perturbs a correction lane, a
    weight byte and an activation group to show the comparison can fail.
    Changing the tile's `VPSUBD` to `VPADDD` fails four tests
    (`TestDotW4A8Tile4RowU8_bitIdentical`, `_rowStride`,
    `TestMatmulBTW4A8_MConsistent`,
    `TestWeightMatW4A8_MConsistentAcrossRow4Dispatch`). The existing matmul
    tests (ragged K, odd M, zero activation rows, panel splits, over-read) pass
    through the new tile on an Intel Core i5-8257U, with `aikit_checks` and with
    `aikit_noavx2`.

    **Rule, written before the timed run.** Whether the tile ships is the
    repository's four-condition rule for a bit-identical speed change:

    1. *Same bits.* One FNV-64a hash over `matmulBTW4A8Into` (serial and over
       four workers) and the row4 `WeightMat` path across 1,164 shapes (M 1-67,
       K 32-4,864 with ragged K, N 1-260, zero activation rows) is the same from
       the tree this branches from (`9efbfe3`) and from this one, with AVX2 on
       and with `aikit_noavx2`, on the Intel laptop and on an AMD Ryzen 9
       5900XT. goinfer's last-row prefill-logit hash over its real checkpoints
       is the same with the old and new aikit at `GOMAXPROCS` 12 and 32.
    2. *Memory not higher.* The tile's scratch replaces the int16 weight row
       with an int8 row plus a correction row of the same size, and adds the
       activation panel (at most 128 KB a worker); goinfer's peak resident
       memory is not higher by more than the panels (12 workers: 1.5 MB), and
       its bytes allocated in a timed prefill are not higher.
    3. *Faster on at least 9 of 10 timed pairs.*
       `BenchmarkMatmulBTW4A8TilePrefill` on the Ryzen (gate K=1536 N=8960 and
       down K=8960 N=1536, M=32 and 512, one worker pinned to a core and 12
       workers pinned to cores 0-11), old tree against new, both test binaries
       from one toolchain, under the machine's exclusive timing lock: five
       rounds of old new new old at `-benchtime 1s`, 10 matched pairs a shape,
       each pair one ratio. Every one of the eight shapes must win at least 9
       of its 10.
    4. *It replaces code.* Yes, by construction: no int16 tile remains.

    The consumer's number is goinfer's time to first token (record in goinfer's
    `docs/measurements`), same goinfer code, aikit at `9efbfe3` against this
    branch, `GOMAXPROCS=12` on the Ryzen: Qwen2.5-Coder 0.5B and 1.5B at 512 and
    3,900 tokens, four processes a cell (A K K A), 10 pairs a cell. Fixed N, one
    window, no early stop.

    | outcome | what follows |
    |---|---|
    | conditions 1-4 hold, and no goinfer cell's median is slower by more than 1% | the tile ships; goinfer moves its pin |
    | a hash differs | nothing ships |
    | a shape wins fewer than 9 of 10 | the tile does not ship; the finding goes to `perf-dead-ends.md` |
    | conditions 1-4 hold and a goinfer cell's median is slower by more than 1% | parked: the maintainer decides |

GPU follow-ups (resident buffers, tiled kernel, batch-tiling) are **goinfer's** —
see `goinfer/gpu` and goinfer's perf docs.

---

## Native K-quant matmul (Q4_K/Q6_K × Q8_K) — evaluated, NOT shipped

**Result: negative for the stated gate.** `docs/internal/archive/task-q8k-integer-accum.md` asked whether a
native integer-accumulation K-quant kernel (the cpubrrr / llama.cpp `ggml_vec_dot_q6_K_q8_K`
algorithm — quantize activations to Q8_K, accumulate sub-block int dot products weighted by
the integer sub-scales, convert to float once per 256-superblock) beats the current decode
path (dequant→int8-requant→`MatmulBTW8A8`, which at decode is just W8A8 over the resident
int8 weight) by **≥1.3× at M=1**. It cannot, for Q6_K — provably.

**Since then** the Q5_K and Q6_K `WeightMat` kinds (`WrapQ5K`, `WrapQ6K`) shipped in v1.78.0;
the result below is the record of the original gate.

**What was built and validated** (kept in `linalg/kquant*.go`, Experimental tier, tested and
correct, but deliberately **not wired into `WeightMat`**): `QuantizeActQ8K` (per-256-block
int8 + f32 scale + exact per-16 bsums); `unpackQ6K`/`unpackQ4K`, bit-identical to
the dequant now in `gguf/` (drift-guarded, `TestKQuantUnpackMatchesEmbed`); scalar
integer-accum dots; and an SDOT path (`dotPartials16SDOT`, one Go→asm crossing per superblock)
bit-exact against the scalar reference. So the arithmetic half works and is fast.

**Measured (Apple M-series, this box, `BenchmarkGEMV_*`, M=1):**

| shape | Q6_K native | W8A8 baseline | ratio |
|---|---|---|---|
| K2048 × N2048 | 2.21 ms | 0.111 ms | **20× slower** |
| K4096 × N4096 | 8.79 ms | 0.196 ms | **45× slower** |

The SDOT does the same MAC count as W8A8 (~0.2 ms); ~98% of the native time is the weight
unpack. A SIMD bit-unpack would cut that — but it cannot cross the gate, because there is a
hard ceiling above any unpack:

**The byte-ratio ceiling.** A native K-quant kernel's only advantage is reading fewer weight
bytes. So the speedup cannot exceed the byte-count ratio:
- If W8A8 is **bandwidth-bound**, Q6_K reads 210 B/superblock vs int8's 256 → at best
  256/210 = **1.22×**, and it still adds unpack+SDOT compute → ≤ 1.22×.
- If W8A8 is **compute-bound**, Q6_K does the *same* SDOT MACs *plus* the unpack → strictly
  more work → ≤ 1.0× (loses).

Either way **Q6_K ≤ 1.22× < 1.3×**: the gate is unreachable regardless of kernel quality, so
the SIMD-unpack asm was not written. Q4_K's ratio is 256/144 = **1.78×** (headroom exists),
but cpubrrr's *own* optimized Q4_K/Q6_K kernel landed **~1.12×** over llama.cpp in practice —
below 1.3× — so Q4_K was not pursued either. This confirms `task-native-q6k-kernel.md`'s
original caution on the last axis it had set aside (compute/throughput): the win is real but
thin, and below this project's bar for adding a native-GGUF weight path.

Where the cpubrrr win actually lives is **MXFP4 MoE (~5×)**, which is a different format and a
missing model family — tracked as goinfer's A2 (`task-mxfp4-gptoss.md`), not here.

Reproduce: `go test -bench GEMV -benchmem ./linalg`.

---

## File reference

```
linalg/dot_{arm64,amd64,generic,other}.{go,s}  dot kernels + build-tag dispatch
linalg/dot_i8*_arm64.s, dotprod_arm64_*.go      int8 NEON / SDOT (HWCAP-selected)
linalg/dot_w4a8_arm64.s, quant_w4a8*.go         fused int4×int8 decode kernel + scalar fallback
linalg/dot_amd64.go                             AVX2 dispatch + CPUID/XGETBV detect
linalg/linalg.go                                Dot*/MatmulBT + SetParallelThreshold/Width
linalg/quant.go                                 Q8/Q4/W8A8 matmuls (+ Into/Batch)
linalg/dequant_i8.go, dequant_i8_{arm64.s,amd64.go}  bulk int8→f32 widen (item 22a)
linalg/matmul_blocked.go, matmul_blocked_q8.go  packed f32 GEMM + fused-widen Q8 (22b)
linalg/dot2x8_fold_{arm64.go,arm64.s,generic.go} 2×8 strip kernel with the fold, leftovers and dst add inside (15)
linalg/attn/fusedattn.go                        fused attention tile: row fold, key-block trim (15)
linalg/attn/fused_softmax{,_arm64,_other}.go, fused_softmax_arm64.s  score scale + max, max subtract (15)
linalg/workspace.go                             reusable scratch (pool.go was pulled — dead-ends §8.1)
linalg/bitvec/hamming*.{go,s}                 NEON Hamming (words==4/12) + generic
linalg/{dot,dot_amd64,width,quant,batch}_test.go   kernel/parity/bench tests
late/late.go                                    MaxSim: Dot8x4 doc-batching + arm64 Dot2x8 query-pairing
encoder/linalg.go, linalg_q8.go                 encoder's cache-blocked matmul (uses linalg.Dot*)
encoder/parallel.go                             single-forward row-parallel (in-flight gate)
```
