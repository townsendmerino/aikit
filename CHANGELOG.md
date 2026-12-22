# Changelog

All notable changes to `aikit` are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html): see
[README.md](README.md#stability-tiers) for the two-tier split — the Hard tier
follows semver (no breaking change before a v3.0), the Experimental tier is
excluded from that promise and may change in any release until it graduates.

## [Unreleased]

## [2.4.0] — 2026-12-22

`perfgate` VERDICT: PASS — no regression vs v2.3.3 above each shape's floor — 46/91 shapes resolve the 5.0% class

sensitivity: 46/91 shapes have a floor ≤ 5.0% (the class this gate targets)

Apple M1 Pro (darwin/arm64, 16 GiB), 98f3874 vs v2.3.3, 2026-12-22 (14:12–14:23 PST), under the exclusive timing lock, Go 1.27.5.

RETRIEVAL: yes — vs v2.3.3, 7 of 28 changed files are in the retrieval zone (internal/ggmltab/fp4.go, linalg/ggml_native.go, linalg/ggml_native_amd64.go, linalg/ggml_native_amd64.s, and 3 more)

> **VULNCHECK EXCEPTION:** Cut on an Apple M1 Pro (`darwin/arm64`) where `tools/vulncheck` declines (`*cuda` modules have no packages off `GOOS=linux`); CI's Linux `govulncheck (every module)` job on `ubuntu-latest` (`Go 1.27.5`) passed across every module in the tree at `bd719f0` (`#164`).

### Added

- `linalg`, `gguf`: native kept-block support and bit-identical M=1 fused row-dot SIMD kernels (arm64 NEON and amd64 AVX2+F16C, no FMA) for five additional low-bit GGUF quantization formats used by GSQ-RCO and dynamic quants: `KindIQ1M` (`IQ1_M`), `KindIQ3XXS` (`IQ3_XXS`), `KindIQ3S` (`IQ3_S`), `KindIQ4NL` (`IQ4_NL`), and `KindIQ4XS` (`IQ4_XS`). All five are exposed through `gguf.GGUFFile.LowBitRaw`, `linalg.WrapGGML`, `linalg.IsGGMLKind`, and `linalg.GGMLRowBytes` (`#164`).

### Fixed

- `bench`, `linalg`, `tools/consumergate`: stabilized warm-up and QPS tests on a fake clock, sampled repack allocation assertions over five runs, and checked the root module explicitly in `consumergate --head` (`#162`, `#163`).

## [2.3.3] — 2026-12-22

`perfgate` VERDICT: PASS — no regression vs v2.3.2 above each shape's floor — 84/107 shapes resolve the 5.0% class

sensitivity: 84/107 shapes have a floor ≤ 5.0% (the class this gate targets)

Ryzen 9 5900XT (linux/amd64) at `GOMAXPROCS=12`, 0175829 vs v2.3.2, 2026-12-22 (11:23–11:37 PST), under the exclusive timing lock, Go 1.27.5. The merged `main` (970a59a) has the same tree.

RETRIEVAL: yes — vs v2.3.2, 4 of 25 changed files are in the retrieval zone (linalg/dot_i8_scaled_amd64.go, linalg/q8_0_dot_arm64.go, linalg/quant_i8_tile_amd64.go, linalg/quant_i8_tile_arm64.go)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 0175829 (2026-12-22T19:37:08Z)

### Changed

- `linalg`: batched int8 (`W8A8`, amd64 AVX2 and arm64 DotProd) and `Q8_0` (arm64 DotProd) products take the activation rows in cache-sized panels, 128 KiB on amd64 and 1 MiB on arm64, instead of passing all of them under each weight row. At 2048 rows, 10 interleaved pairs: int8 takes 26–27% less time on a Ryzen 9 5900XT (12 threads), and on an Apple M1 Pro (6 threads) int8 takes 4–25% less and `Q8_0` 7–42% less. On the M1 Pro, 512 rows and fewer are unchanged. Results are bit-identical.
- `linalg` (amd64, AVX2): int8 products with per-32 activation scales read each weight-column pair once per panel of rows rather than once per row. On the same Ryzen, at 8 to 512 rows, they take 7–25% less time at K = 3072 and 2–8% less at K = 8192, where the smaller gains are within the run's noise. Results are bit-identical.
- `linalg/attn` (amd64, AVX2): `MatmulQKAcc64`, `MatmulAVAcc64` and their `F16` forms take four or two query rows per pass over the keys or values, which are then loaded and widened once for all of them. Exact prefill in goinfer takes 15–17% less time at 2,048 tokens and 4% less at 500 (Qwen2.5-Coder 0.5B and 1.5B, Ryzen 9 5900XT, 12 threads, 10 interleaved pairs). One-row calls are unchanged. Results are bit-identical.
- `linalg/attn`: the `Group` entry points run any group size other than 6 and 7 as one multi-row call instead of a scalar Go loop (f32) or one call per head (`F16`). On amd64, groups of 2, 4 and 8 heads now beat separate per-head calls: with goinfer changed to group them, a decode step at 3,900 tokens takes 9–11% less time (Qwen3 1.7B, Llama 3.2 1B, Mellum 12B, same Ryzen). On arm64 those sizes take 5–16% of their former time, the same as separate calls. `MatmulQKAcc64Group` no longer allocates. Results are bit-identical.

## [2.3.2] — 2026-12-22

`perfgate` VERDICT: PASS — no regression vs v2.3.1 above each shape's floor — 72/107 shapes resolve the 5.0% class

sensitivity: 72/107 shapes have a floor ≤ 5.0% (the class this gate targets)

Ryzen 9 5900XT (linux/amd64), 5667fde vs v2.3.1, 2026-12-22 (05:24–05:39 PST), under the exclusive timing lock, Go 1.27.5.

RETRIEVAL: yes — vs v2.3.1, 1 of 4 changed files are in the retrieval zone (linalg/linalg.go)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 5667fde (2026-12-22T13:39:35Z)

### Fixed

- `linalg`: `parallelSpawnCols` uses v2.3.1's schedule (`chunk / 8` grains, the caller drains as a worker) on Apple silicon only. Every other platform returns to v2.3.0's (`chunk / 4` grains, the caller parks), because the newer one slowed CPU decode on a many-core amd64 desktop: on a Ryzen 9 5900XT at 12 threads, `goinfer` greedy decode of Qwen2.5-Coder int4 went from 72.24 to 76.13 tok/s (0.5B) and from 25.42 to 26.25 tok/s (1.5B) with this change. Results are bit-identical (`#157`).

## [2.3.1] — 2026-12-21

`perfgate` VERDICT: INCONCLUSIVE — 1 regression(s) did not reproduce on a second measurement — not green, not a fail; re-run or investigate

sensitivity: 61/87 shapes have a floor ≤ 5.0% (the class this gate targets) Apple M1 Pro (darwin/arm64, 16 GiB), ac94500 vs v2.3.0, 2026-12-21 (15:42–15:58 PST), under the exclusive timing lock, Go 1.27.5.

> **PERFGATE EXCEPTION: 0 reproduced regressions across two consecutive runs.** In the first run (15:42–15:58 PST, 61/87 shapes resolving ≤ 5.0%), `BenchmarkMatmulBTW8A8Batch_prefill/gateup/M4` (+10.33% vs ±7.84%) did not reproduce on confirmation and read flat in the second run (+8.87% vs ±10.00%). In the second run (15:59–16:16 PST, 59/87 shapes resolving ≤ 5.0%), `BenchmarkMatmulBTW4A8Row4TilePrefill/down/M512/w1` (+3.19% vs ±3.06%) did not reproduce on confirmation and read flat in the first run (+2.48% vs ±6.52%). Across both runs, `BenchmarkKQuantPrefill/q5k` (-87.2% to -87.4%), `BenchmarkKQuantPrefill/q6k` (-86.9%), and `BenchmarkMatmulBTW4A8Row4TilePrefill/down/M2048/w6` (-18.1% to -19.9%) improved.

RETRIEVAL: yes — vs v2.3.0, 22 of 39 changed files are in the retrieval zone (linalg/act32_tile_arm64.go, linalg/act32_tile_arm64.s, linalg/act32_tile_other.go, linalg/actgroup.go, and 18 more)

> **VULNCHECK EXCEPTION:** Cut on an Apple M1 Pro (`darwin/arm64`) where `tools/vulncheck` declines (`*cuda` modules have no packages off `GOOS=linux`); CI's Linux `govulncheck (every module)` job on `ubuntu-latest` (`Go 1.27.5`) passed across every module in the tree at `ac94500`.

### Changed

- `linalg` (arm64, DotProd): 4-row `Q5_K` and `Q6_K` decode (`q5kDot4RowsSDOT`, `q6kDot4RowsSDOT`) and `4×2` prefill tile (`q5kRowConstsNEON`, `q5kTile4x2SDOT`, `q6kTile4x2SDOT`) NEON SDOT assembly kernels, bit-identical to the scalar reference and matching the `Q4_K` schedule (`#153`).
- `linalg/attn` (arm64): binary16 KV (`qkAcc64Group6F16NEON`, `avAcc64Group6F16NEON`) and 7-head grouped (`qkAcc64Group7NEON`, `avAcc64Group7NEON`, `qkAcc64Group7F16NEON`, `avAcc64Group7F16NEON`) `float64`-accumulated NEON decode attention kernels, bit-identical to single-head `MatmulQKAcc64[F16]` and `MatmulAVAcc64[F16]` (`#153`).
- `linalg`: `MatmulBTBatchInto` fuses any homogeneous or mixed `Q4_K`/`Q5_K`/`Q6_K` batch sharing one input dimension under one per-32 activation quantization and one column fan-out (`#153`).
- `linalg`: `MatmulBTBatchInto` wires the `-8` lane-sum fold (`dotW4A8SplitHalf4RowFoldF16`) into `M = 1` `LayoutRow4` batched `W4A8` spans on arm64 and fuses `M > 1` `LayoutRow4` (including repacked-only `row4` weights) across arm64 and amd64; `w4a8Row4TileSpan` on arm64 panels `M`-row activations in `256 KiB` L2 chunks and shards in column space (`#154`).
- `linalg`: `parallelSpawnCols` drains dynamic `chunk / 8` column grains with the caller participating (`workers - 1` spawned goroutines, inline fast-path when `workers <= 1`), and `kqTiled` (amd64) plus grouped `W8A8` skip escaping closure allocation below the workspace parallel threshold (`#154`).

## [2.3.0] — 2026-12-18

`perfgate` VERDICT: PASS — no regression vs v2.2.4 above each shape's floor — 70/103 shapes resolve the 5.0% class

sensitivity: 70/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), f4b510d vs v2.2.4, 2026-12-18 (22:42–22:56 PST), under the exclusive timing lock, Go 1.27.5.

A first run the same day (14:38–14:58 PST, on a box still loaded by the job before it) read INCONCLUSIVE: one regression, `MatmulBTW8A8Batch_prefill/qkv/M32`, that its second measurement did not reproduce.

RETRIEVAL: yes — vs v2.2.4, 11 of 30 changed files are in the retrieval zone (linalg/actgroup.go, linalg/q56k.go, linalg/q8_0.go, linalg/q8_0_amd64.s, and 7 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at f4b510d (2026-12-18T21:55:49Z)

### Added

- `gguf`: `(*GGUFFile).Q8_0Raw` returns a Q8_0 tensor's raw 34-byte-per-32-weight blocks aliasing the file mapping without copying (Experimental).
- `linalg`: native `Q8_0` weight kind — `KindQ8_0`, `Q8_0RowBytes`, `WrapQ8_0`, `Q8_0Native` (Experimental) and `(*WeightMat).Q8_0` (Hard, method on `WeightMat`) — multiplying GGUF `Q8_0` blocks directly with per-32 int8 activations, fused batching in `MatmulBTBatchInto`, and bit-identical arm64 NEON SDOT (`dotQ8_0SDOT`, `q8_0Tile4x1SDOT`) and amd64 AVX2 (`dotQ8_0AVX2`, `q8_0Tile4AVX2`) row and 4-row prompt kernels (#150, #151). On amd64 at one activation row it is slower than `KindInt8`: 1.20× the time on weights read from memory at full width (Ryzen 9 5900XT, #151), so choose it for the file's exact weights and in-place memory.

## [2.2.4] — 2026-12-15

`perfgate` VERDICT: FAIL — 1 regression(s) vs v2.2.3 across 103 shapes, confirmed on a second measurement

sensitivity: 69/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), e7c5254 vs v2.2.3, 2026-12-15 (20:02–20:23 PST), under the exclusive timing lock, Go 1.27.5.

A first run the same evening (19:38–19:59 PST) read the same verdict on the same shape, with 66/103 shapes resolving the 5.0% class.

> **PERFGATE EXCEPTION: 1 shape.** `QuantizeRowInt8/scalar/K32` read +4.2% (floor ±2.0%) and then +4.8% (floor ±3.4%),
> about 82.5 ns against 86 ns. Neither #147 nor #148 changes `linalg/quant.go`, and the other `QuantizeRowInt8` shapes
> (scalar K1536 and K8960, dispatched K32, K1536 and K8960) are flat. The same scalar shapes were in v2.2.0's exception.
> Their cause was not investigated.

RETRIEVAL: yes — vs v2.2.3, 10 of 25 changed files are in the retrieval zone (internal/ggmltab/fp4.go, linalg/dot_w4a8_tile8_amd64.s, linalg/ggml_native.go, linalg/ggml_native_amd64.go, and 6 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at e7c5254 +dirty (2026-12-16T05:17:06Z)

### Changed

- `linalg`: on amd64 AVX2 cores without AVX-512 VNNI the int4 (W4A8) prompt tile runs eight activation rows per weight-row unpack, with activation panels rounded up to 8 rows; outputs are bit-identical at every `M` (#147).
- `linalg`: AVX2 (amd64) and NEON (arm64) row-dot kernels for the native GGUF low-bit formats (IQ2_S, IQ2_XXS, IQ2_XS, IQ1_S, NVFP4, MXFP4, Q2_0) and for `dotLanes8`, bit-identical to the scalar path (#148).

## [2.2.1] — 2026-12-11

`perfgate` VERDICT: PASS — no regression vs v2.2.0 above each shape's floor — 73/103 shapes resolve the 5.0% class

sensitivity: 73/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 21cc416 vs v2.2.0, 2026-12-11 (07:43–07:56 PST), under the exclusive timing lock, Go 1.27.5.

A first run the same morning, started minutes after heavy tests, read FAIL on three shapes (`W8A8SpanShapes/K2048_N2048` +57.9% over a ±37.4% floor, `W8A8SpanShapes/K768_N8192` +143.3% over ±61.7%, `MatmulBTW8A8Batch_prefill/gateup/M128` +720.2% over ±97.9%); the four benchmark binaries built from each side with `-trimpath` are byte-identical.

RETRIEVAL: yes — vs v2.2.0, 1 of 4 changed files are in the retrieval zone (safetensors/safetensors.go)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 21cc416 (2026-12-11T15:57:15Z)

### Fixed

- `safetensors`: a sharded checkpoint whose `model.safetensors.index.json` names the wrong shard for a tensor loads again.
  `OpenSafetensorsShardedMmap` and `OpenSafetensorsShardedFromFS` take a tensor from the shard `weight_map` names when that
  shard holds it, and otherwise from the one other listed shard that holds it, as Hugging Face `transformers` does (it reads
  every listed shard and uses `weight_map` as the file list). Since v1.87.0 such an entry was refused with "that shard does
  not contain it"; the index of `ibm-granite/granite-4.2-3b` at its 2026-09-02 revisions names the wrong shard for 101 of
  363 tensors (corrected upstream on 2026-10-20). A tensor
  that two shards hold is still taken from the one the index names. A named tensor that no listed shard holds, or that two
  shards other than the named one hold, is an error wrapping `ErrFormat` (the first was a plain error before).

## [2.2.0] — 2026-12-09

`perfgate` VERDICT: FAIL — 9 regression(s) vs v2.1.0 across 103 shapes, confirmed on a second measurement

sensitivity: 59/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 7ade31b vs v2.1.0, 2026-12-09 (22:24–22:45 PST), under the exclusive timing lock, Go 1.27.5.

> **PERFGATE EXCEPTION: 9 shapes.** Four are `BenchmarkAttendTileFused_expKind` at np1024 and np2048: `f64math`
> +12.0% and +15.0%, `contract` +25.3% and +29.3%. `AttendTileFused` and `AttendTileFusedContractExp` now call `mm`
> with 32 query rows at a time (`#130`), below `MatmulBT`'s fan-out threshold, so a caller that passes a
> parallel `MatmulBT` and a tall tile no longer gets that matmul's column fan-out. On an Apple M-series Mac the new
> kernel's time on those shapes is the same at 1 and 8 CPUs; at 1 CPU it is faster than v2.1.0, and at 8 it is slower.
> **A caller that wants several cores splits the query rows across its own workers.** The other five are
> `QuantizeRowInt8/scalar` K32, K1536 and K8960 (+3.5% to +8.5%), `W4A8_CanonicalVsSplitHalf/canonical/dotW4A8FoldAVX2`
> (+2.7%) and `W8A8SpanShapes/K1536_N8960` (+3.9%). Their cause was not investigated.

RETRIEVAL: yes — vs v2.1.0, 24 of 135 changed files are in the retrieval zone (embed/model.go, encoder/bert.go, encoder/forward.go, encoder/forward_batch.go, and 20 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 7ade31b (2026-12-10T06:45:02Z)

### Changed

- `gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda` and `gpu/encmetal` build against `aikit/v2` (frozen at v2.1.0), so
  their backends register with the v2 `ann` and `encoder` packages. Not yet tagged: the device tests are hand-run.
- `safetensors` and `tokenizer` are Hard tier again, as their API was while it lived in `embed`, and
  `tools/releasegate` checks them. The mmap openers and the `Tensor` and `ReleaseTensors` members listed in the
  README stay Experimental, as does `gguf`.
- Toolchain: the root and `benchmarks` modules pin `toolchain go1.27.5` (was `go1.27.4`), so CI, the release build and `tools/vulncheck` run on Go 1.27.5. The `go 1.27.0` language line is unchanged, so a consumer's minimum Go is too.
- `linalg/attn`: `AttendTileFused` and `AttendTileFusedContractExp` fold 32 query rows at a time whatever the caller's tile, cut each 512-key block to the keys the folded rows can see, and on arm64 run the score scale with its running max and the max subtract in NEON (`fusedScaleMaxNEON`, `fusedSubNEON`). Output bits are unchanged. `NewFusedAttnScratch` is sized by the fold, not the tile (208 KiB at head dim 64, where a 537-row tile took 1.32 MiB). Serial, at prompt-prefill shapes: 1.43-2.36× faster on an Apple M1 Pro, 1.13-1.77× on an AMD Ryzen 9 5900XT (`#130`). Because `mm` now sees 32 rows, a `MatmulBT` passed as `mm` stays below its fan-out threshold: split rows across your own workers to use more than one core.
- `linalg` (arm64): `MatmulBT`'s blocked path finishes each 2×8 column group in assembly (`dotNEON2x8Fold`: the accumulator fold, the K%4 leftover terms and the add into dst, in the order the Go loop ran them), bit-identical. Serial on an Apple M1 Pro: 1.85× at K=64, 1.50× at K=128, 1.10× at K=768, level at K≥1024 (`#130`).
- `linalg` (amd64): `MatmulBT`'s blocked path takes a row triple across a whole strip of 4-column groups in one assembly call (`dotFMA3x4Fold`: `dotFMA3x4`'s sequence for each group, then the add into dst), bit-identical; it called the kernel once per group and added the twelve sums in Go. A span that is not a multiple of 4 keeps the per-group loop.
- `linalg/attn` (amd64): the fused tile's scale-and-max and subtract passes are AVX2 (`fusedScaleMaxAVX2`, `fusedSubAVX2`), bit-identical to the Go loops. With the strip kernel, `AttendTileFused` is 1.34-1.46× faster serial at prefill shapes on a Ryzen 9 5900XT and 1.42-1.52× on an Intel Core i5-8257U, and `AttendTileFusedContractExp` gains through the same matmul.
- `linalg`: `MatmulBT` and `(*Workspace).MatmulBT` allocate nothing when they run below the fan-out threshold; the fan-out's closure was built, and escaped to the heap, on every call (`#130`).
- `linalg` (amd64, AVX-512 VNNI+VL): a batched W4A8 product (`MatmulBTW4A8*`, group 32, M >= 8) now runs two tile
  kernels built on the VNNI fold where it ran `dotW4A8FoldAVX512VNNI` once per output: `dotW4A8Tile16PairVNNI`
  (sixteen activation rows as eight ZMM row pairs, read from a packed tile biased to unsigned, against weight rows
  taken in 256 KB blocks) and `dotW4A8Tile8RowVNNI` (eight rows, YMM). Each output is bit-identical to the per-row
  kernel's, so a result still does not depend on M (`TestDotW4A8TileVNNI_bitIdenticalToFold`,
  `TestW4A8TileRowsVNNI_bitIdenticalToPerRow`, and `TestMatmulBTW4A8_MConsistent` now sweeps M to 25). Scratch: one
  pooled 16*K-byte tile per worker. On a 4-vCPU Intel Xeon (Emerald Rapids) cloud VM the serial span is 3.2-3.6x
  faster at M = 512 across K x N from 896 x 4864 to 8960 x 1536; an AVX2-only core is unaffected.

### Added

- `linalg/attn`: adds `FusedAttnScratch.VPart` (where a trimmed key block's V rows are copied; a scratch without it keeps full-width blocks, to the same bits), `(*FusedAttnScratch).CanTrim`, `(*FusedAttnScratch).Fits` and `FusedAttnScratchLen` (`#130`).
- `linalg/attn`: exports `FusedAttnTrimMin` (64), the least a key-block trim must remove to be taken. A fold is trimmed only when that many keys lie past the widest upper bound of its rows, so a caller whose rows all see to within `FusedAttnTrimMin` keys of the last key (decode's one row, a causal sweep of at most that many rows) builds its `FusedAttnScratch` without `VPart` and loses nothing (`#131`).
- `tokenizer`: adds `(*Tokenizer).UnknownID`, the id of the unknown token `tokenizer.json`'s model declares (`model.unk_token` for WordPiece and BPE,
  `model.unk_id` for Unigram) and whether it declares one. `UnkID` is unchanged; for BPE it returns 0 both for id 0 and for no `<unk>` at all.

### Fixed

- `embed`: `StaticModel.Encode` and `EncodeBatch` no longer pool unknown tokens. Every id equal to the tokenizer's declared unknown token
  (`tokenizer.Tokenizer.UnknownID`) is left out before pooling, as Model2Vec's `StaticModel.tokenize` removes it, for models with `mapping` and `weights`
  tensors and for models without them; a tokenizer that declares no unknown token drops nothing. A text made only of unknown tokens is now the zero
  vector, as `Encode`'s doc comment said: with `minishlab/potion-code-16M`, whose `weights[UNK]` is 0.0031727 and not 0, `Encode("🙂")` was the
  normalized `[UNK]` row. A text with unknown tokens among known ones moves slightly (on that model, cosine to the reference went from 1−3e-6 to 1 for
  one `[UNK]` in three tokens, and from 0.9952 to 1 for three in nine); a text with none is bit-identical. On a model without `weights`, where `[UNK]`
  counted as much as any other token, the move is larger. The float64 accumulation is unchanged. `testdata/golden.json` is regenerated by
  `scripts/oracle/pin_inference.py` (model2vec 0.12.1) with six `[UNK]` cases added; the 16 earlier vectors moved by at most 3.7e-8 per component.
  A consumer that caches `StaticModel` vectors keyed by the model alone holds the old vectors for texts with unknown tokens until it re-embeds them.

## [2.1.0] — 2026-12-06

`perfgate` VERDICT: PASS — no regression vs v2.0.0 above each shape's floor — 69/103 shapes resolve the 5.0% class

sensitivity: 69/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 13169e8 vs v2.0.0, 2026-12-06 (20:47–21:00 PST), under the exclusive timing lock, Go 1.27.4.

RETRIEVAL: no — vs v2.0.0, 0 of 18 changed files are in the retrieval zone

STATEMENT: no reachable vulnerabilities in 11/11 modules at 13169e8 (2026-12-07T05:01:28Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Added

- `linalg/attn`: adds `MatmulQKAcc64GroupF16` and `MatmulAVAcc64GroupF16` (f16 KV grouped acc64 QK and AV, bit-identical to ungrouped `MatmulQKAcc64F16` / `MatmulAVAcc64F16`) and amd64 AVX2+F16C grouped kernels for `G=6` and `G=7` (both f16 and f32) (`#127`).

### Changed

- `linalg/attn` (amd64, AVX2+F16C): replaces the 16 scalar `VPINSRW`/`VINSERTPS` gathers per dim in `qkAcc64AVX16F16` and `qkAcc64AVX16` with 4 vector loads plus an in-register 4×4 f32 transpose (bit-identical ascending-d f64 accumulation; 1.31× faster f16 QK and 1.14× faster f32 QK on an AMD Ryzen 9 5900XT) (`#127`).

## [2.0.0] — 2026-12-06

`perfgate` VERDICT: INCONCLUSIVE — 2 regression(s) did not reproduce on a second measurement — not green, not a fail; re-run or investigate

sensitivity: 10/87 shapes have a floor ≤ 5.0% (the class this gate targets) Apple Silicon Mac (darwin/arm64), a2f808e vs v1.92.0, 2026-12-06.

> **PERFGATE EXCEPTION:** Zero kernel code changed in `linalg`, `linalg/attn`, `linalg/elem`, or `linalg/bitvec` (only `/v2` module import paths). Both flagged shapes (`K2048_N2048`, `gateup/M4`) did not reproduce on confirmation; re-run on the Linux reference box before publishing if desired.

RETRIEVAL: yes — vs v1.92.0, 98 of 516 changed files are in the retrieval zone (ann/backend.go, ann/flat.go, ann/flat_binary.go, ann/flat_binary_i8.go, and 94 more)

> **VULNCHECK EXCEPTION:** Cut locally on darwin/arm64 where `tools/vulncheck` cannot scan Linux CUDA modules; re-run `GOWORK=off GOTOOLCHAIN=go1.27.4 go run -C tools ./vulncheck` on Linux before publishing.

### Breaking Changes

- **Module path bumped to `github.com/townsendmerino/aikit/v2`** for Go v2 major-version semantics.
- **Split `embed` into focused packages**:
  - `gguf`: GGUF v2/v3 container reader (`OpenGGUF*`, `GGUFFile`) and K-quant/IQ/MXFP4 dequantization (`DequantMXFP4*`).
  - `safetensors`: safetensors container reader (`OpenSafetensors*`, `SafetensorsFile`, `Tensor`, `IsMapped`).
  - `tokenizer`: WordPiece, BPE, and Unigram tokenizers (`LoadTokenizer*`, `Tokenizer`).
  - `embed`: slimmed to Model2Vec static embeddings (`StaticModel`, `Load*`, `L2Normalize`, `Truncate`).
- **Extracted `encoder/splade`**: `SPLADE` (`splade.Load`) and `log1p` kernels moved out of `encoder` into `encoder/splade`, removing `encoder → sparse` from the core DAG. Added `encoder.WordEmbF32` and read-only accessors on `encoder.BERT` (`HiddenStates`, `Tokenizer`, `Safetensors`, `WordEmbeddings`, `MaxSeq`, `HiddenSize`, `VocabSize`, `LayerNormEps`).

## [1.92.0] — 2026-12-06

`perfgate` VERDICT: PASS — no regression vs v1.91.0 above each shape's floor — 67/103 shapes resolve the 5.0% class

sensitivity: 67/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 0dfa986 vs v1.91.0, 2026-12-06 (17:03–17:17 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

RETRIEVAL: yes — vs v1.91.0, 7 of 14 changed files are in the retrieval zone (linalg/dot_w4a8_row4_amd64.go, linalg/dot_w4a8_row4_amd64.s, linalg/repack_w4a8_row4.go, linalg/repack_w4a8_row4_arm64.go, and 3 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 0dfa986 (2026-12-07T00:04:10Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Changed

- `linalg` (amd64, AVX2 + F16C without AVX-512 VNNI+VL): extends `LayoutRow4` (four rows interleaved per 32-weight
  group, split-half nibbles, contiguous scales) to amd64 (`dotW4A8Row4FoldAVX2`, `dotW4A8Row4FoldF16AVX2`,
  `unpackW4A8Row4QuadI16AVX2`). `dotW4A8Row4FoldF16AVX2` widens 32 int8 activations once for four output rows, unpacks
  two rows at a time in 256-bit AVX2 (no `VPUNPCK`), widens four binary16 scales in-kernel with one `VCVTPH2PS`, and
  accumulates into four independent YMM chains bit-identical to `dotW4A8FoldAVX2`
  (`TestDotW4A8Row4FoldAVX2_bitIdenticalToCanonical`, `TestW4A8F16_everyPathMatchesF32`). `M ≥ 4` prefill unpacks each
  quad into four `int16` rows and reuses `dotW4A8Tile4RowW16AVX2` with 128 KB L2 panels. Wired into `WeightMat`
  (`RepackInt4Row4`, `RepackInt4InPlace(LayoutRow4)`, `WrapInt4(LayoutRow4)`, `MatmulBTW4A8Into`, `MatmulBTW4A8Batch`)
  with zero extra memory when repacked in place. On an AMD Ryzen 9 5900XT (`GOMAXPROCS=12`, 2026-12-06):
  `BenchmarkDotW4A8Row4VsCanonical` is 1.34–1.41× faster on one core and reaches 75.7 GB/s on `1.5B_gate` (1.35×),
  74.7 GB/s on `1.5B_down` (1.29×), and 54.1 GB/s on `1.5B_lmhead` (1.09×, 99.4% of DRAM ceiling) on 12 cores; in
  `goinfer` (`--direct-load`, 10 interleaved pairs, bit-identical), Qwen2.5-Coder-0.5B `int4` decode drops
  `10.23 → 8.93 ms/tok` (1.146×, 10 of 10 pairs, HWM `432.6 → 434.8 MiB`) and Qwen2.5-Coder-1.5B `int4` decode drops
  `25.46 → 24.36 ms/tok` (1.045×, 10 of 10 pairs, HWM `1281.5 → 1281.4 MiB`).

## [1.91.0] — 2026-12-06

`perfgate` VERDICT: FAIL — 4 regression(s) vs v1.90.0 across 103 shapes, confirmed on a second measurement

sensitivity: 67/103 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 383166f vs v1.90.0, 2026-12-06 (14:34–14:54 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: 4 shapes on code this release does not change.** `BenchmarkSiLUAMD64/goinfer_f64` +4.06%;
> `BenchmarkW4A8_CanonicalVsSplitHalf/canonical/dotW4A8FoldAVX2` +3.27% and `cold-canonical/dotW4A8FoldAVX2` +2.58%;
> `BenchmarkW8A8SpanShapes/K1536_N8960` +2.57%. None of these paths is modified by this release (`#121` is arm64-only
> `Q4_K` decode, `#122` changes `AttendTileFused`, `#123` adds `SwiGLUAcc64` on amd64). In v1.90.0's and this release's
> test binaries, `dotW4A8FoldAVX2.abi0` (190 B), `w8a8Span` (882 B), and `BenchmarkSiLUAMD64.func2` (337 B) have the
> exact same byte size, and each shifted from a 64-byte boundary (`mod 64 == 0`) to a 32-byte boundary (`mod 64 == 32`).
> Released on this exception by the owner's decision of 2026-12-06.

RETRIEVAL: yes — vs v1.90.0, 5 of 16 changed files are in the retrieval zone (linalg/q4k.go, linalg/q4k_dot.go, linalg/q4k_dot4_arm64.s, linalg/q4k_dot_amd64.go, and 1 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 383166f (2026-12-06T22:34:15Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Changed

- `linalg` (arm64, DotProd): one-row `Q4_K` decode (`matmulQ4K` at M = 1) runs a four-row SDOT kernel (`q4kDot4RowsSDOT`,
  `linalg/q4k_dot4_arm64.s`) that holds one weight row per 32-bit lane and amortizes activation loads across four output
  rows, bit-identical to `dotQ4KSDOT` (`TestQ4KDot4RowsSDOT_bitIdenticalToSingleRow`). On an Apple M1 Pro (16 GB, AC,
  2026-12-06), `BenchmarkQ4KDecode4` is 3.89× faster resident and 2.58× streamed (`19.04 → 7.37 ms`); in `goinfer`,
  phi3-mini at `Q4_K` (depth 128, 10 interleaved pairs) decodes 1.429× faster (`74.57 → 51.66 ms/tok`, 10 of 10 pairs,
  peak memory level).
- `linalg/attn`: `AttendTileFused` default exp path subtracts `mNew` in `float32` and calls `SoftmaxExpAcc64(seg, 0)`
  (four-wide AVX2+FMA and NEON bit-identical `math.Exp`) instead of a scalar `math.Exp` loop, bit-identical to the
  reference (`TestAttendTileFused_bitIdenticalToGoinferRef`). In `goinfer` on an AMD Ryzen 9 5900XT (`GOMAXPROCS=12`,
  2026-12-06), Qwen2.5-Coder-0.5B at 3,900 tokens reads the prompt 1.404× faster (`12,768 → 9,094 ms`, 10 of 10 pairs,
  no added memory).
- `linalg/elem` (amd64, AVX2+FMA): `SwiGLUAcc64` uses a four-lane AVX2+FMA kernel (`swigluAcc64AVX2`,
  `linalg/elem/swiglu_acc64_amd64.s`) that is bit-identical to scalar `math.Exp` over the entire float32 band
  (`TestSwiGLUAcc64_matchesMathExp`, `TestSwiGLUAcc64_float32Band`, 10,616,832 gates). On an AMD Ryzen 9 5900XT
  (2026-12-06), `BenchmarkSwiGLUAcc64` is 4.53× faster (`8.35 → 1.84 ns/elem`); in `goinfer` (`GOMAXPROCS=12`),
  512-token prompt time drops 1.090× on Qwen2.5-Coder-0.5B (`833.8 → 764.8 ms`, 10 of 10 pairs) and 1.074× on
  Qwen2.5-Coder-1.5B (`2,334 → 2,174 ms`, 9 of 10 pairs).

## [1.90.0] — 2026-12-05

`perfgate` VERDICT: PASS — no regression vs v1.89.0 above each shape's floor — 79/101 shapes resolve the 5.0% class

sensitivity: 79/101 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), c8499b7 vs v1.89.0, 2026-12-05 (18:26–18:39 PST), CPU boost off, under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

RETRIEVAL: yes — vs v1.89.0, 4 of 11 changed files are in the retrieval zone (linalg/kq_tile_amd64.go, linalg/kq_tile_amd64.s, linalg/kq_tile_other.go, linalg/q56k.go)

STATEMENT: no reachable vulnerabilities in 11/11 modules at c8499b7 +dirty (2026-12-06T02:20:18Z)

### Changed

- `linalg` (amd64, AVX2): the batched (M ≥ 4) `Q6_K` product runs v1.88.0's four-row prompt tile too (`q6kTile4AVX2`), with the
  same layout, L2 panels and transpose as `q4kTile4AVX2`. A group's codes are `u − 32`. `VPSIGNB` moves the sign onto the activation and `VPMADDUBSW`
  multiplies by |q| ≤ 32, so four `VPMADDUBSW` still add as int16 (≤ 32,512) with no per-row correction and no added scratch. The two 16-value halves
  take their int8 sub-scales by one `VPMULLD`. Each row then runs `dotQ6KAVX2`'s f32 sequence and epilogue, so every output is that kernel's bits
  (`TestMatmulKQ_amd64TileBitIdentical` q6k and q6k-max, saturated at both ends). On an AMD Ryzen 9 5900XT, one core at M = 512, `Q6_K` is 20.5 →
  28.3 GMAC/s (1.38×). In `goinfer` on that machine (boost off, 2026-12-05), phi3-mini at `Q4_K` (Q6_K in half its `ffn_down`) reads a 512-token
  prompt 1.045× as fast as with v1.88.0's code (4.34 → 4.16 s, 10 of 10 pairs), peak memory level. `BenchmarkKQuantPrefill` gains a `q6k` arm and
  there is a `BenchmarkQ6KTile`.

## [1.89.0] — 2026-12-05

`perfgate` VERDICT: FAIL — 6 regression(s) vs v1.88.0 across 101 shapes, confirmed on a second measurement

sensitivity: 83/101 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 65bdef9 vs v1.88.0, 2026-12-05 (13:51–14:11 PST), CPU boost off, under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: 6 shapes on code this release does not change.** `AttendTileFused_expKind` contract np196 +5.1%, np576 +6.2%, np1024
> +6.4%, np2048 +8.8%; `MatmulQKAcc64` depth2048 +2.7%, depth8192 +2.4%. The release adds the native GGUF kinds in new files, plus one
> branch each in `kquantKind`, `matmulKQuant` and `kquantRow` that none of these paths calls. In v1.88.0's and this release's `linalg/attn` test
> binaries, all 55 functions behind these benchmarks (the attention package's functions, plus `linalg.MatmulBT`, `parallelCols` and
> `parallelSpawnCols`) have the same size and the same instruction sequence. Their bytes differ only in call and jump displacements. What moved is
> placement: every one changed between a 64-byte and a 32-byte start. The f64-math variant of the same fused attention and both F16 kernels
> moved the same way and stayed flat. Released on this exception by the owner's decision of 2026-12-05.

RETRIEVAL: yes — vs v1.88.0, 6 of 24 changed files are in the retrieval zone (embed/iq_grids.go, internal/ggmltab/fp4.go, internal/ggmltab/iq_grids.go, linalg/ggml_native.go, and 2 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 65bdef9 +dirty (2026-12-05T21:45:18Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Added

- `linalg`: seven native GGUF weight kinds, `KindQ2_0`, `KindMXFP4`, `KindNVFP4`, `KindIQ1S`, `KindIQ2XXS`, `KindIQ2XS` and `KindIQ2S`
  (Experimental), built by `WrapGGML` over a file's blocks without a copy and read back through `GGML()`; `IsGGMLKind` says
  whether a kind is one of them, and `GGMLRowBytes` gives one row's storage size. They keep a low-bit expert tensor at
  its file size instead of re-quantizing it to int4, which rounds it a second time. The arithmetic is a fixed reference: ggml's dequantization of
  the row, then an f32 dot that sums element k into lane k mod 8 and reduces the lanes in a fixed tree, times an optional output scale (how
  llama.cpp applies a GGUF `.scale` tensor). The kernels are scalar for now, one dequantized row reused across the activation rows; a later SIMD
  kernel is held to the same reference bit for bit. Every value equals gguf-py's dequantization on the golden blocks, the products equal the
  reference written out independently, and a broken table in each family (Q2_0's levels, the e2m1 table, each IQ grid, the sign table) turns the
  golden red.
- `embed`: `(*GGUFFile).LowBitRaw` (Experimental) returns a tensor's raw blocks and ggml type name when it is stored as one of those
  seven types, aliasing the mapping, so a loader can hand them to `WrapGGML`; the kinds' names are the type names lower-cased.
- `testdata/iq_dequant_golden.json`: an `MXFP4` case (subnormal and normal e8m0 scales against every e2m1 code, then random blocks); the other
  cases are unchanged.

### Changed

- `internal/ggmltab` holds ggml's dequantization tables (the IQ codebooks, the sign table, the e2m1 values and the e8m0 and ue4m3 scale decoders),
  which `embed`'s GGUF reader and `linalg` now share. Each is pinned to ggml's own source: the codebooks by the SHA-256 of the C tables in
  `ggml-common.h`, the scale decoders over all 256 inputs against ggml's C functions (`scripts/oracle/fp4_scales_pin.c`).
  `scripts/oracle/gen_iq_grids.py` writes the package and its pin test and now requires `--ggml-common`. `embed`'s dequantization is unchanged.

## [1.88.0] — 2026-12-05

`perfgate` VERDICT: FAIL — 10 regression(s) vs v1.87.0 across 99 shapes, confirmed on a second measurement

sensitivity: 77/99 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), c9ee6f4 vs v1.87.0, 2026-12-05 (11:36–11:56 PST), CPU boost off, under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: 10 shapes on code this release does not change.** `MatmulBTW8A8Batch_prefill` qkv/M4 +14.7%, qkv/M128 +7.9%, gateup/M8
> +10.0%, M32 +10.2%, M128 +9.0%; `QuantizeRowInt8/scalar` K32 +4.8%, K1536 +4.9%, K8960 +3.0%; `W8A8SpanShapes` K1536_N8960 +2.4%, K2048_N2048
> +3.5%; `W4A8_CanonicalVsSplitHalf/cold-canonical/dotW4A8FoldAVX2` +2.5%. The release adds the amd64 Q4_K/Q5_K tiles in new files and a four-line hook
> each in `matmulQ4K` and `matmulQ5K`, and none of these paths calls them. In v1.87.0's and this release's linalg test binaries, all 25 functions behind
> these benchmarks (`matmulBTW8A8Batch`, `w8a8Span`, `w8a8TileRect`, the `dotI8`, `dotI8Scaled32` and `dotW4A8Fold` kernels, `quantizeRowInt8Core`,
> the AVX2 quantizer, `parallelSpawnCols`) have the same size and the same instruction sequence. Their bytes differ only in call and RIP-relative
> displacements. What moved is placement: most changed between a 64-byte and a 32-byte start. The scalar quantizer gave back exactly the 4.7% that
> v1.87.0 gained on unchanged code. **In a model it does not show:** `goinfer` at Qwen2.5-Coder-1.5B `int8` (qkv and gate-up through
> `matmulBTW8A8Batch`), v1.87.0 vs this release, boost off, 10 pairs at 512 tokens: first token 5,491 → 5,451 ms, median ratio 0.989, 3 of 10 pairs
> slower (registered before the run: "shows" needed a median ≥ 1.02 with 8 of 10 slower). Released on this exception by the owner's decision of
> 2026-12-05 (option 1, chosen after option 2's A/B; the alternative was to hold the release and pin the kernels' alignment).

RETRIEVAL: yes — vs v1.87.0, 5 of 12 changed files are in the retrieval zone (linalg/kq_tile_amd64.go, linalg/kq_tile_amd64.s, linalg/kq_tile_other.go, linalg/q4k.go, and 1 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at c9ee6f4 +dirty (2026-12-05T19:09:18Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Changed

- `linalg` (amd64, AVX2): the batched (M ≥ 4) `Q4_K` and `Q5_K` products run four prompt rows per call of a new tile (`q4kTile4AVX2`,
  `q5kTile4AVX2`) where they called the one-row dot for every row and column. The first `M &^ 3` rows of the quantized activation are
  interleaved by four bytes in place, so a weight row's codes, scales and mins are decoded once for four rows, the four `VPMADDUBSW` of a group
  add as int16 before one `VPMADDWD`, and a 4×4 dword transpose replaces the `VPHADDD` fold. Each row then runs `dotQ4KAVX2`'s (or
  `dotQ5KAVX2`'s) f32 sequence and epilogue, so every output is the one-row kernel's bits (`TestMatmulKQ_amd64TileBitIdentical`,
  `TestMatmulKQ_amd64TileExtremes`). The rows run in L2 panels of about 128 KB with the column's weight rows inside. M < 4 and the M mod 4 rows are
  unchanged. On an AMD Ryzen 9 5900XT, one core at M = 512, `Q4_K` is 28.0 → 45.9 GMAC/s (1.64×); in `goinfer` on that machine (boost off,
  2026-12-05) phi3-mini at `Q4_K` reads a 512-token prompt 1.707× as fast as with v1.87.0's code (7.46 → 4.35 s, 10 of 10 pairs) and a 3,900-token
  one 1.261× (2 of 2), peak memory level. `BenchmarkKQuantPrefill` gains a `q5k` arm.

## [1.87.0] — 2026-12-05

`perfgate` VERDICT: FAIL — 1 regression(s) vs v1.86.1 across 95 shapes, confirmed on a second measurement

sensitivity: 78/95 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 24274b2 vs v1.86.1, 2026-12-05 (09:49–10:08 PST), CPU boost off, under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: `BenchmarkQuantizeRowInt8/dispatched/K32`, +2.64% (23.5 → 24.1 ns a call) against its 2.0% floor, reproduced on the second
> measurement. The other 94 shapes are flat or faster.** The code this benchmark times, `quantizeRowInt8Core` and the AVX2 quantizer behind it, is
> byte-for-byte unchanged since v1.86.1 (`linalg/quant.go`, `linalg/quant_act_amd64.go` and `.s` have no diff; the functions are 270 and 162 bytes in
> both test binaries). What moved is their placement. In v1.86.1's linalg test binary both start on a 64-byte boundary; in this one both start 32 bytes
> into their line. The sibling `scalar/K32`, also unchanged code, moved the other way (−4.7%). Read as code layout, not a change to the quantizer. Where the
> quantizer is used, this release's row split makes `goinfer`'s prompt reading faster (phi3-mini at `Q4_K`, 1.465× at 512 tokens). Released on this
> exception by the owner's decision of 2026-12-05 (option 1 of three: release with this note; align the entry and re-run; re-run unchanged).

RETRIEVAL: yes — vs v1.86.1, 47 of 136 changed files are in the retrieval zone (ann/flat_binary.go, ann/flat_binary_i8.go, ann/flat_binary_prefilter.go, ann/flat_i8_persist.go, and 43 more)

STATEMENT: no reachable vulnerabilities in 11/11 modules at 24274b2 +dirty (2026-12-05T18:08:59Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

### Added

- `embed`: the GGUF reader dequantizes ggml type 42, `Q2_0` (64-element blocks: an f16 scale and 2-bit codes for −1, 0, +1, +2), as ggml's
  `dequantize_row_q2_0` does. Unsloth's dynamic 2-bit quants use it for some expert tensors, and a file carrying one was refused at load. The
  golden case in `testdata/iq_dequant_golden.json` is bit-identical to gguf-py's dequantization and to ggml's compiled C (1,280 values), and a
  misread code order or scale position turns it red.

### Changed

- `linalg`: at M > 1, the per-32 activation quantizer behind the `Q4_K`, `Q5_K`, `Q6_K` and grouped `W8A8` products, and the `Q4_K`/`Q5_K` group
  sums, split their rows over the workspace's workers (above `quantizeRowsInto`'s size threshold) instead of running on the calling goroutine
  while the column fan-out waited. Every row is computed whole by one worker, so the results are the same bits; M = 1 is unchanged. In `goinfer`
  on an AMD Ryzen 9 5900XT (boost off, 2026-12-05), phi3-mini at `Q4_K` reads a 512-token prompt 1.465× as fast (11.0 → 7.5 s, 10 of 10 pairs) and
  a 3,900-token one 1.149× as fast (2 of 2); Qwen2.5-Coder-1.5B at `int4` is unchanged (1.003×); peak memory flat.
- `linalg` (arm64, DotProd): the batched (M > 1) products for `Q4_K` weights and for int8 weights under per-32 activation scales run tiles of four
  activation rows by two weight rows (`q4kTile4x2SDOT`, `i8Tile4x2SDOT`). They used to call a one-row dot for every row and column, decoding the
  weight row again each time. The first `M &^ 3` rows of the quantized activation are interleaved by four bytes in place, so SDOT by element
  accumulates one row per lane, and a weight row's scales and mins are decoded once per panel of rows. Every output equals the one-row oracle bit for bit
  (`TestQ4KTile_matmulBitIdentical`, `TestI8Tile_matmulBitIdentical`); M < 4, the M mod 4 rows, cores without DotProd and other architectures are unchanged.
  On an Apple M1 Pro, one core at M = 512: `Q4_K` 12.2 → 91.5 GMAC/s, per-32 int8 15.9 → 136.8. In `goinfer` on that machine (2026-12-04), phi3-mini at
  `q4k` reads a 512-token prompt 5.75× as fast (24.8 → 4.3 s, 10 of 10 pairs) and a 3,900-token one 3.77× (2 of 2); decode is unchanged. Two readings are
  open and being checked: macOS's peak footprint was 2.7% higher at 512 tokens while maximum resident size was level, and decode right after the
  3,900-token prompt read slower in both runs. `BenchmarkKQuantPrefill` is a new perfgate family.

### Fixed

- `tools/skips` (preflight's `go test` row, CI's `skipcensus`): the child's stderr and the re-emitted log were written to one writer from two goroutines,
  so preflight's buffer could lose the whole log, `--- FAIL` lines included; writes are serialized now. Compiler errors (`build-output` events) are
  re-emitted, where a package that did not build used to show only `[build failed]`. The event stream is read without a line-length cap.
- `tools/preflight`, `tools/gpugate`: a `gofmt` that could not start reported the tree as formatted; it is INCONCLUSIVE now, and a non-zero `gofmt` exit
  is a FAIL. `tools/releasegate`: a `git tag` that failed read as "no previous tag", which skips `apidiff` and the API-additions check as a pass; it is
  INCONCLUSIVE now.
- `tools/preflight`: "no cgo deps in core graph" listed dependencies with cgo off while CI lists them with cgo on, so a quarantined module imported only
  from a file that imports `"C"` passed preflight and failed CI. It lists with `CGO_ENABLED=1` now.
- `tools/perfgate`: sub-benchmarks sharing a family and K/N but differing in M, group or kernel form overwrote one another, and only the last was judged;
  colliding rows are keyed by their full names now (the default families' keys are unchanged). A value flag given last with no value panicked; it
  is INCONCLUSIVE now.
- `tools/perfgate`, `tools/releasegate`, `tools/roofline`: test binaries and apidiff baselines went to fixed names in the temp directory, so two runs at
  once overwrote each other's files; each run uses a directory of its own.
- `linalg` (arm64): `MatmulBTQ8Fused` and `MatmulBTQ8FusedInto` at K = 1024 tiled K at 768 where the reference `DequantizeRowsInt8Into` +
  `MatmulBTInto` packs at 1024, so the documented bit-identity failed there. Both now decide on one shared predicate; results move at K = 1024 on arm64
  only, to the reference's bits. amd64 is unchanged.
- `linalg` (amd64): under per-32 activation scales, `MatmulBTBatchInto` over W8A8 weights could give an op different bits from its own `MatmulBTInto`
  call, and different bits at a different worker count, after an op with an odd N. The grouped span now pairs columns from column 0 whatever shard it
  runs; the serial per-op result does not move.
- `linalg`: `WeightMat.MatmulBTW4A8Into` (amd64) documented that the split-half layout never changes a numeric result. Under per-group activation scales it
  does, in the last bits; the doc now states what is bit-stable (per-row activations across layouts; each layout across worker counts) and what is not.
  No result changes.
- `linalg/elem` (arm64): `SoftmaxRowContractInto` and `SoftmaxRowScaledContractInto` returned NaN for a row of nothing but −Inf, where the contract
  promises the uniform row amd64 already gave. The row is now decided in Go before any kernel; every other row is unchanged on both architectures.
- `linalg/bitvec`: `HammingRows` validated no slice lengths, so on the assembly paths a short `codes` or `dst` was read or written past its end. It now
  panics up front; the portable loop also reads only `q[:words]` when `q` is longer.
- `linalg`, `linalg/attn`: the strided bounds checks of `MatmulQKAcc64`, `MatmulAVAcc64`, their `Group` forms and `MatmulBTAcc64Strided` computed the last
  index in plain int arithmetic, so a stride whose product overflows passed the check with a cache far too short. The span is now overflow-checked and
  refused by the entry's own panic.
- `linalg`: K = 0 is the empty product on every int4 path. `int4Row4Usable` accepted a zero-column weight, which reached the arm64 row4 kernels and
  panicked inside a worker; it now declines it. `QuantizeActQ` refused K = 0, so `MatmulBTBatchInto` over int4 weights with an activation group panicked
  where the single-op entries return zeros; it now accepts it.
- `gpu/annmetal`: an index whose codes span 4 GiB or more (`n × dim ≥ 2³²`) was scored from the wrong rows. The kernels computed a row's byte offset in
  32 bits, so row `j` read the codes of row `j − 2³²/dim`, and `EnableGPU` accepted the index. The offsets are 64-bit now
  (`TestMetalBig_rowOffsetPast4GiB`, opt-in with `AIKIT_GPU_BIG=1`).
- `gpu/annmetal`: `QueryBatch` and `ScoreBatch` on a batch needing more than 2³² device threads (`M × N ≥ 2³⁰` at the usual SIMD width — a 4 GiB
  score matrix) returned results built from a mostly unwritten score matrix, with no error: Metal keeps the low 32 bits of a wider dispatch and
  still reports success. Such a batch now runs as several launches (`TestMetalGEMM_splitLaunchMatchesOneLaunch`, `TestMetalBig_batchPast32BitGrid`),
  and an index with too many rows for one query block to fit is declined by `EnableGPU`, which leaves it on the CPU.
- `gpu/encmetal`, `gpu/enccuda`: the resident int8-weight cache was keyed on the weight's address and length alone, so after a model was released
  another model's weight of the same shape at the same address was multiplied with the old model's weights. An entry now also holds the weight's
  scales and a sample of its codes, is served only when they match, and is replaced (its device buffer released) when they do not
  (`TestEncMetal_q8AddressReusedByAnotherWeight`). The CUDA half is the same change and has not been run on a device.
- `gpu/encmetal`, `gpu/enccuda`: when the device refused a larger scratch buffer, the backend fell back to the CPU for that call but kept the
  released buffer and its old capacity, and the next call that fit used it after free. A refused allocation now leaves no buffer
  (`TestEncMetal_growSurvivesARefusedAllocation`). The CUDA half, including the two pinned host staging buffers, has not been run on a device.
- `gpu`: `CopyDeviceBatch` merged adjacent pairs that copy within one buffer even when a later pair read what an earlier one wrote, so the batch
  differed from the same copies issued in order (and on CUDA became one overlapping device copy). Pairs within one buffer merge only while the merged
  source and destination stay disjoint (`TestCoalesce_sameBufferChainMatchesInOrder`).
- `gpu` (Metal): `NewBufferLen(0)`, `NewBufferBytes(0)`, `NewBufferLenOf(d, 0)` and `NewBufferOf` with an empty slice panicked with "out of memory";
  they return an empty buffer. `Buffer.Floats`, `U32s` and `U16s` on a buffer counted in bytes or built from a narrower element type returned a slice
  two or four times longer than the allocation; the views are cut to what the buffer holds (`TestEmptyBufferConstructors`,
  `TestTypedViewsStayInsideTheAllocation`).
- `embed` (byte-level BPE): the GPT-2 pre-tokenizer now splits as HF `tokenizers` does. A whitespace run before a quote gives its last space to the
  quote, so an indented `    'title': …` line splits as `" '"`, `"title"` instead of `" 't"`, `"itle"`. `\s` is now Unicode White_Space, so NBSP and
  the other Unicode spaces are whitespace and not punctuation. `add_prefix_space = true` on a `ByteLevel` pre-tokenizer is honoured (it was read as false),
  and `use_regex = false` fails the load. On the granite-embedding tokenizer, 11 of 2,427 inputs (mostly indented code) used to differ from HF; none do now.
- `embed` (WordPiece): `clean_text` drops private-use characters (Unicode Co, such as Nerd Font glyphs and U+F8FF), as HF does, instead of turning the
  word they touch into `[UNK]`.
- `embed` (Unigram): the XLM-R / e5 pre-tokenizer (`WhitespaceSplit` + `Metaspace`) no longer prepends a second `▁` to a word that already starts with one.
- `embed` (BPE, Unigram): an added token's `lstrip` / `rstrip` flags are honoured, so the whitespace before RoBERTa's, granite's and XLM-R's `<mask>` is
  dropped as it is in HF.
- `embed`: `DequantMXFP4Blocks`, `GGUFFile.RowDequantizer`'s range check and `Tensor.SubF32` return their range errors for a count or start near
  `math.MaxInt` instead of panicking. `Tensor.SubF32Transposed` returns at once when `cols` is 0 (it used to loop over `rows`). `GGUFFile.TensorBytes`
  and `ReleaseTensors` reject a tensor whose dim product overflows, as `Tensor` does. A safetensors shape with a zero dim loads wherever the zero is
  (`[8, 0]` was rejected while `[0, 8]` loaded). A sharded safetensors checkpoint takes each tensor from the shard its `weight_map` names, even when
  another shard also holds that name.
- `encoder` (RoBERTa family): position ids follow `create_position_ids_from_input_ids`, so a pad id inside the input (the literal text `<pad>`) takes
  position `padding_idx` and does not shift the tokens after it. `camembert` and `data2vec-text` checkpoints get the RoBERTa position offset (they
  loaded with none). BERT-family outputs are unchanged.
- `encoder`: `CrossEncoder` pair truncation matches HF's `longest_first` on an odd budget: the longer side keeps the spare token (every 512-position
  cross-encoder has a budget of 509).
- `encoder`: `LoadCrossEncoder` returns an error, and `SPLADE.Expand` returns one, when the checkpoint's `tokenizer.json` is absent or unsupported (both
  panicked). `Load` and `LoadWeights` close the checkpoint's mapping when they fail after mapping it. A negative dim in `config.json` is a load error.
  `BERT.Embed` and `GTE.Embed` return the zero vector for empty ids under CLS pooling, as they do under mean pooling (CLS panicked). A
  `1_Pooling/config.json` that selects `weightedmean` or `lasttoken` pooling is an unsupported-mode error instead of silently using the default.
- `ann`: HNSW left exact duplicate vectors unreachable. Every similarity tie in edge selection went to the lower id, so each copy linked to the same
  lowest-id copies, those pruned the newcomer back out, and every copy after the first 2·M+1 had no layer-0 in-edge: 500 identical vectors answered
  `Query(v, 100)` with 34 hits. An exact tie at layer 0 now goes to the candidate with fewer incoming edges, then the lower id. Graphs whose similarities
  never tie are built byte-for-byte as before (the pinned campaign and format hashes are unchanged); an index built over data with exact duplicates
  gets a different graph in which every copy has incoming edges. Search results keep their ascending-id tie order.
- `ann`: an int8 HNSW of one to three vectors could not be loaded from its own `MarshalBinary` or `WriteTo` output (the loader bounded `dim` at four
  bytes a component). `Load` refused an index built with an `EfSearch` or `EfConstruction` above 1<<20, which `NewHNSW` accepts; it now takes any
  non-negative int32, and `NewHNSW` clamps the two efs and `M` to what the format stores, which changes no result. `Load` accepted `m0 = 0`, after which
  `Add` inserted unreachable nodes; `m0` is now at least `M`. The v5 graph reader's list counts could wrap on a 32-bit target.
- `ann`: `MarshalBinary` on a closed `LoadFlatI8Mmap` or `LoadHNSWMmap` index, and `HNSW.WriteTo`, returned a truncated blob and a nil error; they now
  return an error, as `FlatI8.WriteTo` did.
- `ann`: `FlatBinary` and `FlatBinaryI8` with a huge overquery could wrap `k·overquery` to a small count and return too few hits (none at overquery
  1<<62, k = 4). The candidate count is now bounded by division.
- `topk`: `New` and `Reset` reserved a heap of `k` slots, so `bm25`'s `TopK`/`TopKFilter`, `sparse.Query` and `late`'s `Query` allocated O(k) for a
  k far above the corpus (96 MiB at k = 4M on a three-document index) and panicked at `k = math.MaxInt`. The reservation is capped at 1,024 and the heap
  grows as items arrive; results and allocations at ordinary k are unchanged.
- `bm25`, `sparse`: the shared scoring accumulator cleared only the current query's stamps when its generation counter wrapped (once per 2^32
  queries), so stamps left by a larger index could later make a document read as already scored and drop out of the results.
- `bm25`: `Tokenize` stored lowered-token offsets as int32, so one call on about 1.1 GB of text needing case folding panicked or returned the wrong
  bytes. The offsets are int.
- `fuse`: `RSFWeighted` (and `RSF`) let a NaN score make its item's fused score NaN, which mis-ordered the other items, and a NaN first in a ranking
  poisoned the whole ranking; a NaN score now takes no part in the min-max and contributes 0, as an absent item does. Finite scores whose spread
  overflows to +Inf normalized to NaN; that case is now computed on halved values. Other inputs fuse exactly as before.
- `chunk/regex`: definition lines that also match an attach pattern (Java `@interface A {}`, a TypeScript `*gen() {}`) made the attach walk
  quadratic: 8,000 such lines took 14 s. The walk resumes from the previous definition; the chunks are unchanged.
- `chunk`, `chunk/markdown`: `ChunkFile` sent `.mdx` and `.markdown` files to the line chunker (`chunk.Language` mapped only `.md` to `markdown`). A
  line opening with three backticks followed by another backtick (an inline code span) was taken for a fence that never closed, swallowing every later
  heading. A `#` line or setext underline at four or more columns of indent (an indented code line) was taken for a heading.

## [1.86.1] — 2026-12-04

`perfgate` VERDICT: PASS — no regression vs v1.86.0 above each shape's floor — 72/93 shapes resolve the 5.0% class

sensitivity: 72/93 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), b1b0c49 vs v1.86.0, 2026-12-04 (07:16–07:31 PST), CPU boost off, under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

STATEMENT: no reachable vulnerabilities in 11/11 modules at b1b0c49 (2026-12-04T15:33:38Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).
RETRIEVAL: yes — vs v1.86.0, 1 of 5 changed files are in the retrieval zone (linalg/quant_act_amd64.s)

### Fixed

- `linalg` (amd64): the AVX2 activation quantizer's setup moved three constants with legacy-encoded `MOVQ`s after writing YMM registers, and each one
  stalled on the dirty upper halves, about 250 ns a call. It now uses the VEX form; the arithmetic and the results are unchanged. The `Q4_K`, `Q5_K` and
  `Q6_K` products call the quantizer once per 32 values, so they paid it on every group: `BenchmarkQuantizeRowInt8/dispatched/K32` is 271.7 → 24.0 ns on an
  AMD Ryzen 9 5900XT (12 of 12 interleaved runs), and a whole row of 1,536 is 576 → 330 ns. In `goinfer` on that CPU (boost off, 2026-12-03), phi3-mini at
  `Q4_K` reads a 512-token prompt 1.37× as fast (16.2 → 11.8 s, worst of 4 pairs 1.36×) and decodes 1.08× as fast (4 of 4 pairs); Qwen2.5-Coder-1.5B at `int4` is unchanged
  (1.001×), peak memory flat. `linalg/attn`'s `SoftmaxExpAcc64` had one such load, once a row, changed the same way.
  `TestAsm_noLegacySSEWriteWithDirtyUpperHalves` scans every amd64 assembly file for the fault.

## [1.86.0] — 2026-12-03

`perfgate` VERDICT: PASS — no regression vs v1.85.0 above each shape's floor — 58/85 shapes resolve the 5.0% class

sensitivity: 58/85 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 7fae852 vs v1.85.0, 2026-12-03 (09:32–09:45 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

STATEMENT: no reachable vulnerabilities in 11/11 modules at 7fae852 (2026-12-03T17:31:40Z) Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).
RETRIEVAL: yes — vs v1.85.0, 3 of 22 changed files are in the retrieval zone (linalg/dot_w4a8_splithalf_tile_amd64.s, linalg/dot_w4a8_tile_amd64.s, linalg/quant_w4a8_tile_amd64.go)

### Changed

- `linalg` (amd64): the canonical W4A8 `M >= 4` prefill tile (`w4a8TileRows`) now unpacks each `int4` weight row once per
  `128 KB` activation panel into pooled `int16` scratch (`unpackW4A8RowI16AVX2`), widens activation rows straight from memory
  (`VPMOVSXBW m128`, `dotW4A8Tile4RowW16AVX2`), and sweeps activation rows in L2-resident `128 KB` panels instead of
  re-streaming all `M` rows per output column (`dotW4A8SplitHalfTile4RowAVX2` gains the memory-operand widen as well).
  Bit-identical to `dotW4A8FoldAVX2` (`TestDotW4A8Tile4RowW16_bitIdenticalToFold`, `TestMatmulBTW4A8_MConsistent`,
  `TestW4A8TileRowsPanel_bitIdenticalAcrossPanels`). On an AMD Ryzen 9 5900XT (`1` and `12` workers),
  `BenchmarkMatmulBTW4A8TilePrefill` is 1.62–2.00× faster across all 8 shapes (48/48 interleaved pairs), and `goinfer`'s
  `int4` CPU prefill at 12 workers is 1.649× faster on Qwen2.5-Coder-1.5B (`3,767 → 2,293 ms` TTFT at `K = 512`, 10/10 pairs;
  `1.391×` at `K = 3,900`) and 1.422× faster on Qwen2.5-Coder-0.5B (`1,303 → 917 ms`, 10/10 pairs, 2026-12-03), peak memory flat.
- `linalg/attn` (arm64): `SoftmaxExpAcc64` runs blocks of four scores through a NEON kernel that replays `math/exp_arm64.s`'s main path
  with the same operations in the same order, and still adds the exps one at a time in ascending order. A block holding a
  shifted value that is neither 0 nor in magnitude within [2⁻²⁸, 708] goes through `math.Exp` itself. Bit-identical to the scalar loop: every float32 in [-40, -0], and each
  exp's own float64 bits in every lane (`TestSoftmaxExpAcc64_eachExpBits`). On an Apple M1 Pro core it is 3.46× the scalar loop (1.78
  against 6.15 ns a score), and goinfer's CPU decode at depth 3,900 is 1.076× on Qwen2.5-Coder-0.5B and 1.040× on the 1.5B (10 of 10
  interleaved pairs each, 2026-12-02), peak memory flat.

## [1.85.0] — 2026-12-02

`perfgate` VERDICT: FAIL — 2 regression(s) vs v1.84.0 across 83 shapes, confirmed on a second measurement

sensitivity: 56/83 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), acae80a vs v1.84.0, 2026-12-02 (15:17–15:35 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: shipped on the maintainer's decision of 2026-12-02.** Both regressed shapes are one function that this release
> does not change, and the evidence points to where the linker put it.
>
> **The two regressions,** both reproduced on the second measurement:
> - `QuantizeRowInt8/scalar/K1536` +4.59% (floor ±3.11%)
> - `QuantizeRowInt8/scalar/K8960` +3.95% (floor ±3.00%)
>
> The 1, 5 and 15-minute loads at the start were 0.05, 0.99 and 1.76.
>
> **Why it ships:**
> 1. **No existing amd64 source changed.** The module's only non-test code changes are the new `linalg/elem/swiglu_acc64*` files.
> 2. **The function moved, unchanged.** In linux/amd64 builds of the two versions' test binaries, `quantizeRowInt8CoreScalar` has the same 67
>    instructions, apart from six embedded addresses, and starts 0 bytes past a 64-byte boundary in v1.84.0 and 32 in this release.
>    That points to code layout. No timing has proved it.
> 3. **It is the reference copy.** Outside tests, only `linalg`'s kernel self-check calls it. The quantizer that consumers run,
>    `QuantizeRowInt8/dispatched`, reads −0.17% at K1536 and +0.62% at K8960.
>
> `MatmulBTW8A8Batch_prefill/gateup/M32` also crossed its floor once (21.3 ms against 1.49 ms, floor ±81.36%) and did not reproduce. It is
> the benchmark that v1.84.0's exception describes as flipping between two speeds.

STATEMENT: no reachable vulnerabilities in 11/11 modules at acae80a (2026-12-02T22:18:45Z) Intel Core i5-8257U (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).
RETRIEVAL: no — vs v1.84.0, none of 13 changed files is in the retrieval zone

### Added

- `linalg/elem`: `SwiGLUAcc64(gate, up []float32)`, the SwiGLU activation with a float64 SiLU,
  `gate[i] = float32(x / (1 + math.Exp(-x))) * up[i]`, in place. On arm64 it runs four elements at a time, replaying
  `math/exp_arm64.s`'s main path and the two divisions on float64 pairs; a block holding a value with |x| outside [2⁻²⁸, 708] goes
  through `math.Exp` itself, and other arches run the scalar loop. Bit-identical to the scalar expression: all 647,102,464 float32
  gates with |x| in [2⁻²⁹, 800] (`TestSwiGLUAcc64_float32Band`, a 1-in-61 sample unless `AIKIT_EXHAUSTIVE=1`), and special values in
  every lane. On an Apple M1 Pro core it is 4.1× the scalar loop (1.74 against 7.15 ns an element), and goinfer's CPU decode at depth
  128 is 1.071× on Qwen2.5-Coder-0.5B and 1.050× on the 1.5B (10 of 10 interleaved pairs each, 2026-12-02).

### Changed

- `tools/perfgate`: `BenchmarkSwiGLUAcc64` is a family on every architecture, and the roofline census gains `SwiGLUAcc64`.

## [1.84.0] — 2026-12-02

`perfgate` VERDICT: FAIL — 1 regression(s) vs v1.83.0 across 79 shapes, confirmed on a second measurement

sensitivity: 53/79 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 36137d8 vs v1.83.0, 2026-12-02 (08:00–08:17 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain).

> **PERFGATE EXCEPTION: shipped on the maintainer's decision of 2026-12-02.** The regressed shape flips between two speeds on
> this box, and this release changes no amd64 code on its path.
>
> **The one regression:** `MatmulBTW8A8Batch_prefill/gateup/M128`, 85 ms against v1.83.0's 5.46 ms (+1455.72%, floor ±241.01%),
> reproduced on the second measurement. The box was quiet: the 1, 5 and 15-minute loads at the start were 0.08, 0.06 and 0.26.
>
> **Why it ships:**
> 1. **The shape has two speeds, whatever the version.** v1.83.0 itself read 85.1 ms on it the night before, in its own release
>    run on the same box, and 5.46 ms in this one. The slow speed is about 41 GMAC/s and the fast one about 645. The cause is not
>    known yet, and finding it is tracked as its own item.
> 2. **The amd64 code is the same.** `linalg`'s non-test amd64 source differs from v1.83.0's by one comment. Its other changes
>    are arm64 files, files whose build tags exclude amd64, and tests.
>
> **The limit of this gate here:** the release's kernels are arm64 only, so this box cannot measure them. The evidence for them
> is 10 of 10 interleaved pairs faster on an Apple M1 Pro (under "Changed").

STATEMENT: no reachable vulnerabilities in 11/11 modules at 36137d8 (2026-12-02T14:34:28Z) Intel Core i5-8257U (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).
RETRIEVAL: yes — vs v1.83.0, 9 of 79 changed files are in the retrieval zone (encoder/gte.go, linalg/actgroup.go, linalg/dot_i8_scaled_arm64.go, linalg/dot_i8_scaled_arm64.s, and 5 more)

### Changed

- **`linalg`: arm64 runs the Q4_K matmul and the W8A8 matmul under per-32 activation scales with SDOT kernels**
  (`q4kIntDotsSDOT`, `i8GroupDots32SDOT`) instead of portable Go loops. The second also serves the Q5_K and Q6_K tensors that
  goinfer widens to int8 on arm64. Every output is bit-identical to before (`TestQ4K_arm64BitIdentical`,
  `TestDotI8Scaled32_arm64BitIdentical`, and through `matmulQ4K` and `matmulW8A8Grouped`), and goinfer's
  `testdata/kernel_fingerprints.json` does not change. On an Apple M1 Pro, goinfer's CPU decode of a Phi-3-mini Q4_K_M file went
  from 276 to 68 ms per token (median of 10 interleaved pairs against v1.82.0, 10 of 10 faster, 2026-12-01 and 02). A core
  without DotProd runs the Go loops as before. `Q5_K` and `Q6_K` weights held natively are unchanged.
- `tools/perfgate`: `BenchmarkKQuantDecodeDots` (Q4_K and per-32 W8A8 at M = 1) is a family on every architecture, and the
  roofline census gains `MatmulW8A8Grouped_g32_M1`.
- `encoder` (tests): 15 more goldens are generated with `refforward` from committed inputs files
  (`go generate -run refforward ./encoder/`), and 11 Python oracle scripts are deleted. No product code changes.

## [1.83.0] — 2026-12-01

`perfgate` VERDICT: FAIL — 5 regression(s) vs v1.82.0 across 75 shapes, confirmed on a second measurement

sensitivity: 51/75 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 9 5900XT (linux/amd64), 6dc1183 vs v1.82.0, 2026-12-01 (21:29–21:46 PST), under the exclusive timing lock, Go 1.27.4 (the root go.mod's toolchain). The reference box's CPU changed from a Ryzen 7 3700X on 2026-11-30, so this is the first comparison measured on the new CPU.

> **PERFGATE EXCEPTION: shipped on the maintainer's decision of 2026-12-01.** The five regressions are code-layout shifts in
> perfgate's benchmark binaries, not changes to the kernels.
>
> **The five regressions:**
> - `AttendTileFused_expKind/np1024/contract` +5.92% (floor ±2.22%)
> - `AttendTileFused_expKind/np2048/contract` +5.80% (floor ±2.12%)
> - `MatmulBTW8A8Batch_prefill/qkv/M4` +13.84% (floor ±2.00%)
> - `W4A8_CanonicalVsSplitHalf/cold-canonical/dotW4A8FoldAVX2` +2.75% (floor ±2.00%)
> - `W8A8SpanShapes/K1536_N8960` +3.91% (floor ±2.53%)
>
> A sixth, `AttendTileFused_expKind/np576/contract` (+5.21%, floor ±4.97%), did not reproduce on the second measurement.
>
> **Why it ships:**
> 1. **No amd64 code on these paths changed since v1.82.0.** The `linalg` changes in this release are arm64-only plus test
>    files, and `attn` only adds `SoftmaxExpAcc64`.
> 2. **The kernels moved, unchanged.** In the amd64 test binaries every regressed kernel has the same size in both builds and
>    sits 32 bytes away modulo 64: `dotW4A8FoldAVX2` 0→32, `matmulBTW8A8Batch` 0→32, `w8a8Span` 0→32, `attn.attendTileFused`
>    0→32.
> 3. **A second possible cause.** The run started at a 1-minute load of 0.86, but a 5-minute load of 6.30, right after another
>    timed run.
> 4. **The consumer's own binary is faster.** goinfer's end-to-end A/B on its own binary, with aikit `e9274af`
>    (`SoftmaxExpAcc64` on v1.82.0) linked, read decode at depth 3,900 faster on every model: Qwen2.5-Coder-0.5B 1.143×, 1.5B
>    1.057×, Phi-3 mini 1.025×, 10/10 pairs each (goinfer `docs/measurements/cpu-softmax-exp-2026-12-01`).
>
> Pricing hot-loop alignment, so that layout cannot move a kernel's speed, is tracked as its own item.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 6dc1183 +dirty (2026-12-02T05:46:58Z) The tree was dirty only in CHANGELOG.md (this section). AMD Ryzen 9 5900XT (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.8.0.
RETRIEVAL: yes — vs v1.82.0, 5 of 28 changed files are in the retrieval zone (encoder/bert.go, internal/cpufeat/dotprod_darwin.go, linalg/dot_w4a8_tile_arm64.s, linalg/matmul_w4a8_tile_arm64.go, and 1 more)

### Added

- `attn`: `SoftmaxExpAcc64(row []float32, shift float64) float64`, the f64 decode softmax's exponent pass. It stores
  `float32(math.Exp(float64(row[s]) - shift))` in place and returns the sum of the f64 exps, added in ascending order. On amd64
  with AVX2 (which implies FMA, so `math.Exp` takes its FMA path) it replays `math/exp_amd64.s`'s FMA path four lanes at a time
  with the same IEEE operations in the same order. A block holding a value outside [-708, 709] after the shift goes through
  `math.Exp` itself, and other arches run the scalar loop.
  - **Bit-identical** to the scalar loop: `TestSoftmaxExpAcc64_matchesMathExp`, and `_exhaustiveFloat32Band` over every float32
    in [-40, -0], on an AVX2 host and on Zen 3.
  - **One core** (a Ryzen 9 5900XT, a 3,900-score row): 4.7× the scalar loop.
  - **In goinfer's CPU decode at depth 3,900** (10 interleaved pairs each, 2026-12-01): Qwen2.5-Coder-0.5B 1.143×, 1.5B 1.057×,
    Phi-3 mini 1.025×, peak memory flat.

### Changed

- `linalg` (arm64): the M>1 W4A8 tile over the row4 layout unpacks each weight quad once per column span instead of once
  per four activation rows. `unpackW4A8Row4QuadI8` writes a quad's centred int8 weights to a pooled per-call scratch
  (128 bytes a group: 35 KB at K = 8960, nothing resident), and `dotW4A8Row4Tile4x4I8` replaces `dotW4A8Row4Tile4x4`,
  loading those bytes where it unpacked them. Every output is the bits `dotW4A8SplitHalf4Row` gives its activation row, as
  before (`TestDotW4A8Row4Tile4x4I8_bitIdenticalToSplitHalf4Row`, `TestMatmulBTW4A8_MConsistent`). On an Apple M1 Pro,
  `BenchmarkMatmulBTW4A8Row4TilePrefill` reads 1.14–1.23× (72 of 72 interleaved pairs faster), and goinfer's Qwen2.5-Coder
  1.5B int4 CPU prefill at K = 512 spends 16% less in its int4 projections (time to first token 2,123 → 1,829 ms), measured
  interleaved against v1.82.0 on 2026-12-01. goinfer's `testdata/kernel_fingerprints.json` does not change.
- `cpufeat`: `DetectDotProd`'s darwin comment is in doc-comment form, which the pinned staticcheck asks for (ST1020). No
  behavior change.
- `encoder` (tests): the MiniLM golden is generated with `refforward`, and `pin_minilm.py` is deleted.

## [1.82.0] — 2026-11-27

`perfgate` VERDICT: PASS — no regression vs v1.81.0 above each shape's floor — 17/75 shapes resolve the 5.0% class

sensitivity: 17/75 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 7 3700X (linux/amd64), cf0a6fd vs v1.81.0, 2026-11-27 (06:39–06:51 PST), under the exclusive timing lock, Go 1.27.4.

STATEMENT: no reachable vulnerabilities in 11/11 modules at cf0a6fd +dirty (2026-11-27T14:52:09Z) The tree was dirty only in CHANGELOG.md (this section). AMD Ryzen 7 3700X (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.8.0.
RETRIEVAL: no — vs v1.81.0, none of 9 changed files is in the retrieval zone

### Changed

- `embed`: `GGUFFile.ReleaseTensors` also drops the released bytes from the page cache on linux/amd64 and linux/arm64
  (POSIX_FADV_DONTNEED on the mapped file, which a mapped GGUF now keeps open there until `Close`), through the new `mmap.DropFileCache`. Releasing only
  the mapping left the file's pages cached, so a load converting a file larger than free memory pushed the kernel to reclaim
  the converted copy, swapping some of it, while the source's cache filled. A later read of a released tensor re-reads the
  file (identical bytes, a disk read where the cache would have served it). A page-cache folio that also holds bytes still
  mapped stays until they are released too.

## [1.81.0] — 2026-11-26

`perfgate` VERDICT: PASS — no regression vs v1.80.0 above each shape's floor — 17/75 shapes resolve the 5.0% class

sensitivity: 17/75 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 7 3700X (linux/amd64), 7cbd8bd vs v1.80.0, 2026-11-26 (21:20–21:32 PST), under the exclusive timing lock, Go 1.27.4.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 7cbd8bd +dirty (2026-11-27T05:32:26Z) The tree was dirty only in CHANGELOG.md (this section). AMD Ryzen 7 3700X (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.8.0.
RETRIEVAL: no — vs v1.80.0, none of 4 changed files is in the retrieval zone

### Added

- `embed`: `GGUFFile.ReleaseTensors(names ...string)`, the GGUF twin of `SafetensorsFile.ReleaseTensors`: drops a mapped
  file's resident pages for tensors a loader has converted and will not read again (MADV_DONTNEED on Linux; advisory, a
  released page re-faults identical bytes; a no-op on a heap-backed file). A loader that requantizes a large `.gguf` no
  longer has to hold the whole source resident beside what it built. `GGUFFile.TensorBytes(name)` reports a tensor's
  stored size, so such a loader can price what it holds in flight.

## [1.80.0] — 2026-11-25

`perfgate` VERDICT: PASS — no regression vs v1.79.0 above each shape's floor — 19/69 shapes resolve the 5.0% class

sensitivity: 19/69 shapes have a floor ≤ 5.0% (the class this gate targets) Ryzen 7 3700X (linux/amd64), 2123a84 vs v1.79.0, 2026-11-25 (19:34–19:46 PST), under the exclusive timing lock, Go 1.27.4.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 2123a84 (2026-11-26T03:33:02Z). Intel Core i5-8257U (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.10.0.

This release carries `linalg`'s surface rework, a **breaking change inside v1** (no v2 module path): `linalg` had been
Experimental as a whole since 2026-11-24 for it. The attention, element-wise and binary-vector kernels move to
`linalg/attn`, `linalg/elem` and `linalg/bitvec`; `vision` is removed (it moved into goinfer on 2026-10-26); and the
quantized matmuls are reached through `WeightMat` (`WrapInt4` with a `Layout`, `MatmulBTInto`, `MatmulBTBatchInto`)
instead of raw slices, except five documented exceptions. `linalg`'s `WeightMat` door returns to the Hard tier as an
explicit list, which the release gate checks from the next release. The numerics do not change: goinfer's kernel
fingerprint table is byte-identical through the rework. Each change is listed below; consumers port with goinfer's
committed rewrite (`scripts/aikit_surface` in goinfer).

RETRIEVAL: yes — vs v1.79.0, 147 of 606 changed files are in the retrieval zone (ann/backend.go, ann/flat_binary.go, ann/flat_binary_i8.go, ann/flat_binary_prefilter.go, and 143 more)

### Changed (breaking: the linalg surface rework, `linalg` is Experimental)

- **`linalg`'s `WeightMat` door is Hard again, as an explicit list** (LS8): the types `WeightMat` (with its methods),
  `Workspace`, `Kind`, `Layout`, `BatchOp`, `ActQ` and `Kernels`; `Dot`, `MatmulBT`, `MatmulBTInto` and
  `MatmulBTBatchInto`; the `Wrap*` and `Quantize*` constructors, `RepackInt4InPlace` and `PreferredInt4Layout`; the
  `Kind*` and `Layout*` constants; `ActiveKernels` and the three process defaults. README § "Stability tiers" and
  `tools/releasegate`'s new `hardSyms` list the same names (a test holds them equal, and each to a declaration); apidiff
  judges only those names in `linalg`, from the release after this one (`hardFrom`: the previous tag must be v1.80.0 or
  later), so this release's own breaks are not judged against v1.79.0. The rest of `linalg`, and `linalg/attn`,
  `linalg/elem` and `linalg/bitvec`, stay Experimental.

- **Five raw-slice matmuls stay exported as documented exceptions** (LS6, step 4, decided 2026-11-25):
  `MatmulBTQ8Fused` and `MatmulBTQ8FusedInto` (the encoder), `MatmulBTW8A8Pre` (ann) and `MatmulBTW4A8F16Into` and
  `MatmulBTW4A8F16Pre` (goinfer's fused gate‖up). linalg's package doc lists each with its caller and the WeightMat form
  it waits for, and `TestDoc_rawSliceExceptionsListed` fails on an exported quantized raw-slice matmul the list leaves out.

- **The raw-slice int8 and int4 matmuls goinfer reached are unexported** (LS6, step 4, second part): `MatmulBTQ8`,
  `MatmulBTQ8Into`, `MatmulBTW8A8`, `MatmulBTW8A8Into`, `MatmulBTW4A8Into` and `MatmulBTW4A8Row4Into`. A caller wraps
  its rows in a `WeightMat` (`WrapInt8`, `WrapInt4`, which copy nothing) and calls `MatmulBT`/`MatmulBTInto`, which
  dispatch to the same kernels. Five raw-slice forms stay exported until the decision on their callers: the encoder's
  `MatmulBTQ8Fused` and `MatmulBTQ8FusedInto`, `ann`'s `MatmulBTW8A8Pre`, and goinfer's `MatmulBTW4A8F16Into` and
  `MatmulBTW4A8F16Pre`.
- **The int4 repack helpers and the f32-widening int4 accessors are unexported** (LS2, part 2): `RepackInt4Row4Quad`,
  `RepackInt4Row4ScalesQuad`, `RepackInt4Row4ScalesQuadF16`, `RepackInt4SplitHalfRow`, `RepackW4A8SplitHalf`,
  `RepackW4A8Row4Scales`, `RepackW4A8Row4Deshared`, `RepackW4A8Row4DesharedScales`, and the Deprecated `WeightMat.Int4`
  and `WeightMat.Int4Row4` (read `Int4F16` and `Int4Row4F16`). Only linalg's own code and tests called them; goinfer's
  three tests that took `Int4` through an interface read `Int4F16`. The names only tests outside linalg reach stay: the
  policy setters and their getters, the A/B test hooks, `SelfCheck`'s report fields, and the quantizers and reference
  kernels other packages' tests compare against (`QuantizeGroupsInt4`, `F32ToF16Scales`, `DequantizeRowInt4`,
  `MatmulBTAcc64`, `MatmulBTAcc64Strided`, `QuantizeActivationsGroupedInto`; in `linalg/elem` `GELUTanhF32` and
  `GELUTanhInto`). `MatmulBTW4A8Into` and `MatmulBTW4A8Row4Into` go with LS6 step 4.

- **Raw-slice matmuls nothing outside `linalg` calls are unexported** (LS6, step 4, first part): `MatmulBTGGUFQ4K`,
  `MatmulBTGGUFQ6K`, `MatmulBTQ4`, `MatmulBTQ4Into`, `MatmulBTW4A8`, `MatmulBTW4A8Row4DesharedInto`,
  `MatmulBTW4A8Row4PrefetchInto` and `MatmulBTW4A8Row4TileInto`. Each is reached through `WeightMat` (the K-quant kinds,
  `QuantizeInt4`'s weight) or is a benchmark arm linalg's own tests run. The rest of the family follows as `encoder`, `ann`
  and goinfer move to `WeightMat`.

- **One batch call through `WeightMat`** (LS6, step 2): `MatmulBTBatchInto(ws, a, M, ops []BatchOp)` with
  `BatchOp{W *WeightMat; Dst []float32}` replaces `MatmulBTW8A8Batch`, `MatmulBTW4A8Batch`, `W8A8Op` and `W4A8Op`. A batch of
  W8A8 weights, or of int4 weights with one group, sharing K and the activation-group stamp, quantizes the activation once
  and runs under one fork/join through the same kernels, each op through the layouts its weight holds (row4 when present;
  split-half only for a weight without canonical bytes). Any other batch runs `MatmulBTInto` per op, and so does an int4
  batch whose repacked-only weight the fused kernel cannot serve (M > 1, or a row count not a multiple of 4), where the old
  call panicked. Each op's output is the bits `MatmulBTInto` gives it. The op descriptors live in the `Workspace`, so a
  steady-state batch allocates nothing. In goinfer: `W8A8Op{BQ: wmInt8(w), Scales: wmScales(w), Dst: d, N: n}` and the
  `W4A8Op` built by `wmW4A8Op(w, d)` both become `BatchOp{W: w, Dst: d}`.

- **One int4 constructor with a layout** (LS6, step 1): `WrapInt4(q, scales16, rows, cols, group, layout) (WeightMat, bool)`
  with `type Layout` (`LayoutCanonical`, `LayoutRow4`, `LayoutSplitHalf`; `String()` returns the names
  `WeightMat.Int4Layout` reports), `RepackInt4InPlace` with the same arguments for canonical bytes permuted in place, and
  `PreferredInt4Layout(rows, cols, group)` for the layout this CPU's kernel runs. A repacked layout is accepted only when it
  is the preferred one (ok=false otherwise, nothing retained or written); canonical is always ok. Scales are binary16 only.
  They replace `WrapInt4` (f32 scales), `WrapInt4F16`, `WrapInt4Row4`, `WrapInt4Row4F16`, `WrapInt4Row4Only`,
  `WrapInt4Row4OnlyF16`, `WrapInt4SplitHalfOnly`, `WrapInt4SplitHalfOnlyF16`, `RepackInt4Row4InPlace`,
  `RepackInt4Row4InPlaceF16`, `RepackInt4SplitHalfInPlace`, `RepackInt4SplitHalfInPlaceF16`, `Int4Row4Usable` and
  `Int4SplitHalfUsable`. The form that attached separately supplied row4 bytes to a canonical weight (`WrapInt4Row4`) has
  no replacement: no consumer's production code called it, and `RepackInt4Row4` derives the same bytes. Wrapping and the
  in-place repack stay two calls because the second consumes the caller's slices. In goinfer: `WrapInt4F16(...)` becomes
  `WrapInt4(..., LayoutCanonical)`, `WrapInt4Row4OnlyF16` `WrapInt4(..., LayoutRow4)`, `RepackInt4Row4InPlaceF16`
  `RepackInt4InPlace(..., LayoutRow4)`, and `Int4Row4Usable(r, c, g)` `PreferredInt4Layout(r, c, g) == LayoutRow4`.

- **The two kernel A/B switches leave the public surface** (LS6, step 3, narrowed 2026-11-24): `SetInt4WeightScheme` and
  `Int4WeightScheme`, which only linalg's tests used, are unexported. `SetW4A8RowFold` and `W4A8RowFold` become the test hooks
  `SetW4A8RowFoldForTest` and `W4A8RowFoldForTest`, which goinfer's arm64 A/B test calls. `SetParallelThreshold`,
  `SetParallelWidth` and `SetActQuantGroup` stay as the process default that a `Workspace` overrides (and
  `WeightMat.SetActQuantGroup` overrides per weight).

- **`WeightMat.Kind` returns a typed `linalg.Kind`** (LS6, step 1): a string type with constants `KindF32`, `KindF16`,
  `KindBF16`, `KindInt8`, `KindInt4`, `KindQ4K`, `KindQ5K`, `KindQ6K` and `KindNone`, whose `String()` returns today's
  names byte for byte (`TestKind_stringsAreStable`). A comparison with a string constant compiles unchanged; a use as a
  plain string adds `.String()`.

- **Names nothing outside their package called are unexported** (LS2, from the type-checker census in
  `docs/internal/linalg-census-2026-11.md`, re-run per package after the split): in `linalg/elem` `ErfF32`, `ExpF32`, `GELUF32`,
  `TanhF32`, `ExpF32Into`, `GELUInto`, `SiLUInto`, `SoftmaxRowInto`, `SoftmaxRowScaledInto`; in `linalg/attn`
  `FusedAttnScratch.Fits`; in `linalg/bitvec` `PackSignBits`; in `linalg` `Dot4x4`, `HasFusedQ8Kernel`, `Q8K`, `QuantizeActQ8K`,
  `QuantizeActivationsInto`, `MeasuredFMAPeakGFLOPS`, `SumActGroupsInto`, `Workspace.MatmulBTAcc64` and
  `Workspace.MatmulBTAcc64Strided`. `Workspace.ActQuantGroup`, which nothing called, is deleted. The quantized family's
  entry points, constructors and setters change with the `WeightMat` door (LS6), not here.

- **The binary-vector kernels move from `linalg` to `linalg/bitvec`**: `PackSignBits`, `PackSignBitsRow`, `PackedWords` and
  `HammingRows`, unchanged but for the package. `ann` and ken call them; bitvec imports `internal/cpufeat` (amd64) and nothing
  from `linalg`, and carries its own output-contract cases, kernel-registry rows and over-read adapters. The retrieval zone
  holds it whole.

- **The attention kernels move from `linalg` to `linalg/attn`**: `MatmulQKAcc64`, `MatmulAVAcc64`, their `Group` and `F16`
  forms, `AttendTileFused`, `AttendTileFusedContractExp`, `FusedAttnScratch`, `NewFusedAttnScratch`, `FusedAttnKeyBlock` and
  `GatherVBlockMajor`: 12 names, unchanged but for the package. attn imports `linalg/elem` and nothing from `linalg`; its tests
  compare against `linalg`'s `MatmulBT` and `MatmulBTAcc64Strided`. It carries its own output-contract cases, kernel-registry
  rows and over-read adapters.

- **The elementwise kernels move from `linalg` to `linalg/elem`**: `ExpF32`, `TanhF32`, `ErfF32`, `GELUF32`, `GELUTanhF32`,
  `SiLUF32` and their `*Into` forms, the contract forms (`ExpContractInto`, `GELUContractInto`, `GELUTanhContractInto`,
  `SiLUContractInto`, `SoftmaxRowContractInto`, `SoftmaxRowScaledContractInto`) and `SoftmaxRowInto`/`SoftmaxRowScaledInto`:
  19 names, unchanged but for the package. A caller replaces `linalg.X` with `elem.X`; goinfer's rewrite rules list them.
  The package carries its own output-contract cases, kernel-registry rows and over-read adapters.

### Removed

- **`vision` and `examples/vision`, the one removal from the Hard tier** (decided 2026-11-24). The SigLIP/ViT towers moved into
  goinfer on 2026-10-26, the package has been frozen since v1.76.0, and nothing imports it: no file in goinfer, ken or tack, and in
  aikit only `examples/vision`. Its fixtures under `testdata/` and its five oracle scripts go with it. A build that imports
  `aikit/vision` keeps working on the tags before this release. It leaves the release gate's Hard list with it, so the
  gate's apidiff no longer reads it.

### Changed

- **`perfgate` judges seventeen benchmark families, finds each by name in a list of packages, and fails on a listed family it
  cannot find** (`tools/perfgate/families.go`). New: the K-quant kinds (`BenchmarkQ56KvsInt8`, `BenchmarkQ4KvsSplitHalf`), the f16
  acc64 attention kernels (`BenchmarkMatmulQKAcc64F16`, `BenchmarkMatmulAVAcc64F16`, added beside their f32 twins) and amd64's
  contract transcendentals (`BenchmarkExpF32KernelsAMD64`, `BenchmarkSiLUAMD64`). Each family names the arches whose build defines
  it: the old list ran `BenchmarkSoftmaxRowKernels` and `BenchmarkSiLUKernels`, which exist on arm64 only, on amd64 too, and
  `BenchmarkMatmulBTW4A8SplitHalfTile`, amd64 only, on arm64, where nothing defined them and nothing said so.
  `TestDefaultFamilies_resolveInSource` holds the table to the source on linux and darwin arm64 and linux and windows amd64.
  A family is matched across the tag boundary by benchmark name, so one that moves package is still compared; a listed family
  no package of the working tree defines fails the gate before anything is measured (exit 6). `--pkg` takes a comma-separated
  package list and `--bench` a comma-separated list of benchmark names (it took a regex).
- **`linalg` is Experimental as a whole from 2026-11-24 until its surface rework lands** (README § "Stability tiers"): the rework
  removes and moves exported names, so `linalg.Dot`, `linalg.MatmulBT` and the int8/int4 quant kernels leave the Hard tier meanwhile;
  the names that survive return to it as an explicit list in the release gate. The gate now checks what the README calls Hard:
  `mmap` and `vision` join its apidiff packages, and `encoder.Backend`, `RegisterBackend` and `NewBackend` leave its exemption list
  (`tools/releasegate`, `TestReadmeTiers_matchGate` holds the README's Hard list and the gate's lists equal).
- **`linalg`'s CPU-feature flags, their detection and the `aikit_no*` fallback tags live in one internal package,
  `internal/cpufeat`** (from `linalg`'s `has*`/`detect*` variables, its `cpuid`/`xgetbv` probes and its `force_no*` files). Every
  dispatcher reads the one copy, so `SelfCheck`'s repair and each forced fallback keep governing a kernel package split out of
  `linalg` later. No exported name changes: `ActiveKernels` and `ForcedFallbacks` report the same strings under each tag
  (compared on linux/amd64 for the untagged build and each amd64 tag), and the forced-fallback tests pass under each tag.

### Added

- **`tools/roofline`: a per-kernel roofline census.** It covers each kernel perfgate or goinfer's kernelprint names (`linalg`'s
  `BenchmarkRooflineCensus`, 27 kernels), single-threaded, at a 128 KiB and a 128 MiB operand. Each row reports operand GB/s,
  GMAC/s and its fraction of this box's roof. The roofs are measured by `BenchmarkRooflineRoofs`: the f32 FMA peak, the SDOT
  issue probe on arm64, and a streaming-read probe with a resident cross-check. An amd64 int8 roof is cited with
  `--int8-roof`. It writes the table under `docs/bench-records/` with the CPU and the commit. Its arithmetic is tested on planted
  timings. The readings follow `docs/bench-records/roofline-registration.md`.
- **`tools/linalgcensus`: who reaches each exported name of `linalg`, by the type checker** (`go run -C tools ./linalgcensus
  --goinfer <dir> --ken <dir> --tack <dir>`). It compiles every consumer against this tree through a generated go.work, checks
  every Go file of each checkout on at least one configuration (GOOS/GOARCH, tags, GOEXPERIMENT) chosen to cover them all, and
  splits each name's reach into linalg, its tests, aikit's other packages, goinfer, ken and tack, production and tests. It ends in
  one VERDICT line. The table at aikit and its consumers' heads on 2026-11-24 is `docs/internal/linalg-census-2026-11.md`.
- **`embed` reads GGUF type 40, NVFP4** (`dequantNVFP4Block`): 64-element blocks of four 16-element sub-blocks, each with an
  unsigned e4m3 scale and 8 bytes of e2m1 nibbles, low nibble to element `j` and high to `j+8`, as ggml's `dequantize_row_nvfp4`
  reads them. The scale decodes as ggml's `ggml_ue4m3_to_fp32` does: the top bit is ignored and `0x00` and `0x7F` are zero. The
  per-tensor scale is a separate GGUF tensor, which the caller applies. Held bit-exact against gguf-py's `gguf.quants` on every
  scale byte against every code (`TestIQDequant_matchesReference/NVFP4`); a wrong e2m1 entry, ModelOpt's sequential nibble order
  or an honored scale sign bit each turns it red (`TestNVFP4Dequant_goldenCatchesPlants`).
- **`embed` reads GGUF types 16, 17 and 18: IQ2_XXS, IQ2_XS and IQ3_XXS** (`dequantIQ2XXSBlock`, `dequantIQ2XSBlock`,
  `dequantIQ3XXSBlock`), as ggml's `dequantize_row_iq2_xxs`, `_iq2_xs` and `_iq3_xxs` read them. Their grids and the shared
  sign table `ksigns_iq2xs` are dumped from gguf-py into `embed/iq_grids.go`, and `gen_iq_grids.py --ggml-common` proves each
  table byte-equal to `ggml-common.h`'s. The golden uses every grid entry and sign index of each type, bit-exact against
  gguf-py; one wrong grid magnitude, one wrong sign-table entry, or a misread field order turns it red
  (`TestIQXXSDequant_goldenCatchesPlants`).
- **`embed` reads GGUF types 3, 7, 19, 29, 34 and 35: Q4_1, Q5_1, IQ1_S, IQ1_M, TQ1_0 and TQ2_0**, as ggml's
  `dequantize_row_*` read them. IQ1_S and IQ1_M share `iq1s_grid` (2048 × 8 values in {-1, 0, 1}, plus a ±0.125 delta per
  group), dumped from gguf-py and proven byte-equal to `ggml-common.h`'s. IQ1_M's f16 super-scale is assembled from the top
  nibbles of its four scale words. TQ1_0 packs five trits a byte as a fraction of 243. All six types are bit-exact against
  gguf-py, IQ1_S on every grid entry. A misread field order or (for IQ1) one wrong grid value turns the golden red
  (`TestLowBitDequant_goldenCatchesPlants`).

### Fixed

- **The exported 4-row W4A8 matmuls refuse a CPU without DotProd by name instead of dying with SIGILL** (arm64:
  `MatmulBTW4A8Row4Into`, `MatmulBTW4A8Row4TileInto`, `MatmulBTW4A8Row4PrefetchInto`, `MatmulBTW4A8Row4DesharedInto`). Their
  kernels are SDOT throughout, and only `WeightMat`'s path checked for the instruction; a caller of the exported functions on a
  core without it (a Cortex-A72, or under `aikit_nodotprod`) now gets "requires DotProd (SDOT); use MatmulBTW4A8Into"
  (`TestRow4Matmuls_refuseWithoutDotProd`).
- **Under `GOEXPERIMENT=simd`, the element-wise and softmax kernels no longer read past a short tail** (`linalg`: `ExpF32Into`,
  `SiLUInto`, `GELUInto`, `GELUTanhInto`, `TanhInto` and the `SoftmaxRow*Into` family, with their `Contract` forms; `encoder`'s
  log1p pooling). Their last partial vector went through `simd.LoadFloat32sPart` and `StorePart`, which on amd64 read a whole vector,
  past the end of the slice: a fault when the input ends at a mapping, and a read of the next bytes otherwise. The tails now stage
  through a zeroed stack buffer (`loadF32Part`, `storeF32Part`); outputs are bit-identical. The default build is unaffected
  (`TestElementwise_noReadPastShortTail`, `TestLog1pPoolInto_noReadPastShortTail`, which place each input against a guard page).
- **`MatmulBTW4A8Row4Into` (arm64) refuses a K that is not a positive multiple of 32 with a workspace activation group set**, as it
  already did without one. That path skipped the check and indexed past the 4-row weights, whose layout stores 16 bytes per 32-wide
  group (`slice bounds out of range [:16] with capacity 8` at K=1; `TestMatmulBTW4A8Row4Into_raggedKRefusedWithActGroup`).
- **`embed` refused a legitimate tensor of a type denser than 0.25 bytes per element when it filled the data section.**
  `RowDequantizer` bounds an untrusted tensor's element count by the data section's size before multiplying its dims; the
  bound assumed at most 4 elements a byte, and IQ1_S stores 5.12 (TQ1_0 4.7, IQ1_M 4.6). It is now 6.
  `TestIQDequant_goldenThroughGGUF` reads a section-filling tensor of every type the reader admits.

- **The dequant golden is compared bit for bit**, where it allowed a relative 1e-4: every type in it already matched exactly. Each
  case is also read through a one-tensor GGUF, so each type's byte size is checked with its kernel
  (`TestIQDequant_goldenThroughGGUF`), and `TestOutputContract_dequantWritersOverwrite` covers every type the reader admits
  rather than a list.

- **The pre-push hook works from a linked git worktree** (`tools/gpumod`, `RepoRoot`). git exports `GIT_DIR` to a hook run from a
  linked worktree, and `git rev-parse --show-toplevel` then answers the cwd, so `preflight` took `tools/` for the root and every
  package failed to load. `RepoRoot` asks git without the inherited `GIT_DIR` and `GIT_WORK_TREE`, and its walk-up fallback also
  stops at a worktree's `.git` file (`TestRepoRoot_linkedWorktreeUnderHookEnv`, `TestRepoRoot_walkUpStopsAtGitFile`).
- **A group size of 0 is refused by name instead of dividing by zero**: `DequantizeRowInt4`, `QuantizeGroupInt4Row`,
  `QuantizeActivationsGroupedInto` and `SumActGroupsInto` panic with "group must be > 0, got 0", as `QuantizeGroupsInt4` already did,
  where they crashed with an integer divide by zero (or, at a negative group, an index out of range). **An empty source converts to
  nothing**: `F32ToF16Slice` with an empty `src`, and `QuantizeF16` at rows×cols = 0, returned a slice-bounds panic
  (`TestGroupZero_refusedByName`, `TestF16_emptySource`). Found by the tiny-shape sweep of linalg's exported entry points.

## [1.79.0] — 2026-11-24

`perfgate` VERDICT: FAIL — 3 regression(s) vs v1.78.0 across 47 shapes, confirmed on a second measurement

sensitivity: 13/47 shapes have a floor ≤ 5.0% (the class this gate targets) nobara (Ryzen 7 3700X, linux/amd64), 94429c9 working tree vs v1.78.0, 2026-11-24, under the timing lock, Go 1.27.4.

> **PERFGATE EXCEPTION: the three regressions are code placement, not this release's code.** They are
> `BenchmarkAttendTileFused_expKind/contract` at np576 (+6.20%, floor 2.00%), np1024 (+6.87%, 2.98%) and np2048 (+6.95%, 3.61%),
> with the `f64math` siblings flat. None of the code those benchmarks run changed since v1.78.0 (`fusedattn.go`, `exp_contract*.go`,
> `matmul.go`). The dispatch functions added to `attn_acc64_amd64.go` move every contract-exp function by 32 B mod 64 (`go tool nm`).
> A test registered before it ran (`docs/release-evidence/v1.79.0/placement-test.md`) added one 32-byte function to v1.78.0's own
> source, reproducing that placement, and read it 6.6–7.0% slower on the same three shapes (10 pairs each, A B B A, every shape past
> its bar): **REPRODUCES**. Approved by the maintainer, 2026-11-24. The perfgate run that started under load (`perfgate-run1-under-load.log`)
> is not evidence.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 94429c9 +dirty (2026-11-25T01:51:27Z). nobara (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.8.0.

This release adds f16-source acc64 attention kernels and a 16-key amd64 QK kernel. Together they let a consumer read an f16 KV cache in
place, at two bytes an element, with results bit-identical to the f32 kernels on the widened cache, and run QK faster wherever the key
stride is not a multiple of 4 KiB. On nobara (Ryzen 7 3700X), goinfer's CPU decode of Phi-3-mini at depth 3,900 read 3.19× faster on an
f16 cache through the in-place read than through a widen into scratch, and 1.103× faster on the 16-key kernel under its 64 B row pad.

RETRIEVAL: no — vs v1.78.0, none of 17 changed files is in the retrieval zone

### Changed

- **The amd64 acc64 QK kernel runs sixteen keys at a time** (`linalg/attn_acc64_amd64.s`, `qkAcc64AVX16`): four 4-key blocks as
  four accumulators in one pass over d, where the 4-key kernel kept one accumulator chain per block and waited out the FMA latency
  every dim. Each key is still one f64 lane folded over ascending d, so `MatmulQKAcc64`'s scores are bit-identical
  (`TestQkAcc64AVX16_matchesAVX4AndGo`); the 4-key kernel takes the last N%16 keys. On a Ryzen 7 3700X at Phi-3-mini's layer shape
  (3,900 keys, 32 heads of 96) the 4-key kernel read the cache at 16.0 GB/s against `MatmulAVAcc64`'s 29.9 GB/s on the same bytes.
  The 16-key kernel declines a key stride that is a multiple of 4 KiB, where its sixteen live rows share one L1 set and it ran slower
  than the 4-key kernel (`BenchmarkQkAcc64Stride`, one thread, medians: 308 µs against 193 µs at a 12 KiB stride, 125 µs against 191 µs
  padded by 64 B); the 4-key kernel takes those calls.
  A dispatch guard: the scores are bit-identical either way (`TestQkAcc64Keys16_declinesAtAnAliasingStride`).

### Added (Experimental tier)

- **`MatmulQKAcc64F16` and `MatmulAVAcc64F16`: the acc64 attention kernels over a cache stored as IEEE binary16**
  (`linalg/matmul_acc64_f16.go`). Each half is widened exactly as it is read, so the results equal `MatmulQKAcc64` and
  `MatmulAVAcc64` on the widened cache bit for bit (`TestMatmulQKAcc64F16_matchesF32OnWidened`,
  `TestMatmulAVAcc64F16_matchesF32OnWidened`), while the cache is read at two bytes an element and never widened into scratch.
  Kernels: AVX2 + F16C on amd64 (`qkAcc64AVX16F16`, `avAcc64AVX32F16`) and NEON on arm64 (`qkAcc64NEON16F16`,
  `avAcc64NEON32F16`, FCVTL on load); Go loops elsewhere and for the remainders.
  On amd64 the f16 QK dispatch has the 16-key kernel's stride guard, falling to a 4-key f16 kernel (`qkAcc64AVX4F16`) at a 4 KiB-multiple
  key stride (`TestQkAcc64KeysF16_strideGuard`, `TestQkAcc64AVX4F16_matchesAVX4OnWidened`).

## [1.78.0] — 2026-11-20

`perfgate` VERDICT: PASS — no regression vs v1.77.0 above each shape's floor — 9/47 shapes resolve the 5.0% class

sensitivity: 9/47 shapes have a floor ≤ 5.0% (the class this gate targets) nobara (Ryzen 7 3700X, linux/amd64), b4e420f vs v1.77.0, 2026-11-20, under the timing lock, Go 1.27.4.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 043fa45 (2026-11-20T20:44:31Z). mbp2 (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4), govulncheck v1.10.0.

This release adds native Q5_K and Q6_K `WeightMat` kinds with AVX2 kernels, so a Q4_K_M GGUF's Q5_K and Q6_K tensors run as the file stores them instead of widened to int8. On nobara, goinfer's CPU Phi-3-mini q4k decode runs 1.102× faster with them (10/10 pairs), and its logits sit closer to an f32 load's.

RETRIEVAL: yes — vs v1.77.0, 6 of 9 changed files are in the retrieval zone (linalg/q4k.go, linalg/q56k.go, linalg/q56k_amd64.s, linalg/q56k_dot.go, and 2 more)

### Added (Experimental tier)

- **Q5_K and Q6_K `WeightMat` kinds, the Q4_K kind's siblings** (`linalg/q56k.go`). A Q4_K_M GGUF stores some
  tensors at Q5_K and Q6_K (Phi-3-mini: every fused qkv at Q5_K, half the down projections and the LM head at
  Q6_K, 43% of its bytes). A consumer that widened those to int8 read more bytes than the file holds and rounded
  them a second time; these kinds multiply the file's super-blocks verbatim, with per-32 int8 activations like Q4_K.
  - `WrapQ5K` / `WrapQ6K` wrap the super-blocks without copying, `Q5KRowBytes` / `Q6KRowBytes` size a row, and
    `WeightMat.Q5K` / `WeightMat.Q6K` return the bytes. `MatmulBT`, `MatmulBTInto`, `Row` and `Kind` ("q5k", "q6k")
    dispatch on the kind.
  - Kernels: `dotQ5KGo` and `dotQ6KGo` are the oracles; `dotQ5KAVX2` and `dotQ6KAVX2` (AVX2 + F16C, detected as for
    Q4_K) compute eight groups per FMA. Q6_K's two sub-scales per group are applied in int32, exactly.
  - `KQuantNative` reports whether the K-quant kinds have an arch kernel on this CPU (amd64 with AVX2 + F16C today).
    Without one they run the Go oracle, far slower than int8, so a consumer choosing a kind for speed should widen.
  - kquant.go's scalar Q4_K/Q6_K × Q8_K matmul stays the recorded negative result it was; these kinds do not use it.

## [1.77.0] — 2026-11-17

`perfgate` VERDICT: PASS — no regression vs v1.76.0 above each shape's floor — 16/47 shapes resolve the 5.0% class

sensitivity: 16/47 shapes have a floor ≤ 5.0% (the class this gate targets) nobara (Ryzen 7 3700X, linux/amd64), 311261c vs v1.76.0, 2026-11-17, under the timing lock, Go 1.27.4.

STATEMENT: no reachable vulnerabilities in 11/11 modules at 311261c +dirty (2026-11-17T22:57:05Z). nobara (linux/amd64), Go 1.27.4 (GOTOOLCHAIN=go1.27.4).

This release removes `audio` (the promised minor after its v1.76.0 deprecation), makes `Flat`/`FlatI8` `QueryFilter` skip disallowed rows before scoring, and adds `bm25.Index.TopKFilter`.

RETRIEVAL: yes — vs v1.76.0, 9 of 134 changed files are in the retrieval zone (ann/flat.go, ann/flat_i8.go, bm25/query.go, bm25/tokenize_plain.go, and 5 more)

### Removed

- **`audio` is removed.** The package (Experimental: the Gemma 4, Whisper, Voxtral and Qwen3-ASR audio towers) moved
  into goinfer, which maintains it as `internal/audio`. It carried a `Deprecated:` notice in v1.76.0, with removal
  promised for the following minor; this is that minor. Nothing in goinfer, ken or tack imports `aikit/audio`. A build
  that still does keeps working on v1.76.x and earlier, where the package is frozen at v1.75.0's code. `vision`, which
  moved at the same time, is in the Hard tier and stays, frozen, until a v2.
- The retired gpu modules are deleted from the tree: the four tower backends (`gpu/qwencuda`, `gpu/qwenmetal`,
  `gpu/visioncuda`, `gpu/visionmetal`), which moved into goinfer, and `gpu/webgpu`, which nothing imported. They were
  retired at v1.76.0. No `go.mod` in goinfer, ken or tack required any of them. Their existing tags
  (`gpu/qwencuda/v0.1.1`, `gpu/qwenmetal/v0.1.1`, `gpu/visioncuda/v0.1.0`, `gpu/visionmetal/v0.1.0` and earlier) keep
  resolving, so a build pinned to one is unaffected; `gpu/webgpu` never had a tag.

### Changed

- `Flat.QueryFilter` and `FlatI8.QueryFilter` skip a disallowed row before scoring it instead of scoring every row and
  filtering before the select, so a narrow scope costs in proportion to the scope. Results are bit-identical to before.
  `FlatBinary` and `FlatBinaryI8` keep their existing filtered path.
- The Go 1.27 `go fix` modernizers were applied across the module (`for range n`, `min`/`max`, `maps`/`slices`
  helpers, `strings.SplitSeq`, `sync.WaitGroup.Go`): mechanical rewrites with no intended change in behavior. In the
  core they touch nine non-test files, in `audio`, `bm25`, `embed`, `linalg` and `vision`, and they are the only
  source changes there since v1.76.0. `linalg`'s parallel matmul path keeps its explicit `wg.Add`/`go`/`defer wg.Done`.
- `tools/gpupins` holds the four GPU backends that stay (`gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda`, `gpu/encmetal`)
  to their freeze: a root `aikit` require other than v1.75.0 now fails the check, as a `gpu` require off the v0.35.x
  series already did. `--fix` still writes only the `gpu` require. No module's requirements change.
- A new test, `internal/importrules`, pins the core module's import graph: the aikit and external packages each
  package imports, checked against `go list` for linux, windows and darwin on amd64 and arm64, and that nothing in the
  core reaches `gpu/` or `chunk/treesitter`. `docs/architecture.md`'s package diagram is redrawn from it. No import
  and no public API changes.
- README: the two "current release" lines said v1.21.0. They no longer state a version (they point at this file), so
  there is nothing to go stale. The package table's dependency column and the intro are corrected (`bm25`, `ann`,
  `linalg` and `embed` use `mmap`; the core also uses `golang.org/x/sys`), and `internal/importrules` now checks that
  column against the import graph.
- Each release now says whether it could change retrieval results or the retrieval API. A new tool,
  `tools/retrievalmark`, answers from the files changed since the previous tag and prints a `RETRIEVAL: yes` or
  `RETRIEVAL: no` line for the release's section here; `tools/releasegate` refuses a release without the line, or with
  a `no` the files contradict. The retrieval zone it judges against is listed in `docs/architecture.md`. A consumer
  that uses only the retrieval packages can skip its parity and recall checks on a `no` release. Of the 30 releases
  v1.51.1 to v1.76.0, 16 would have been `no`.
- CI now checks each published nested module on main against the versions its `go.mod` requires: a new job runs
  `tools/consumergate --head`, which copies the module out, drops its `replace` directives and vets it with
  `GOWORK=off` against the proxy (and tests it, outside `gpu/`). `chunk/treesitter` also gets a leg against the tree.
  `docs/architecture.md` gains a section on how the nested modules are versioned; it and the README no longer say
  `chunk/treesitter` is versioned in lockstep with the core. No module's requirements change.
- CI now vets, lints and tests the `tools` module (a new `tools module` job). Its tests were hand-run before, including
  the check the `RETRIEVAL` mark rests on, and it had never been linted: 19 `errcheck` findings are cleared. Two were
  real: `perfgate` read an unparsable `--visits` or `--target` as zero (it now stops, INCONCLUSIVE), and `preflight`
  reported `go test` as passed when it could not be started (it now reports INCONCLUSIVE).
- The root release steps were dry-run for v1.76.1 (nothing was tagged) and corrected, in the tools where possible:
  - `perfgate` prints its verdict as `` `perfgate` VERDICT: … ``, the form the gate reads, so the line is pasted as
    printed. It measures a tree dirty only in `CHANGELOG.md` (the release section is written first) and stops on any
    other uncommitted change; `--allow-dirty` measures anyway and marks the line `NOT RELEASE EVIDENCE`.
  - `vulncheck` refuses to run off Linux or off the root `go.mod`'s toolchain, and says why. Both used to produce an
    INCOMPLETE or falsely VULNERABLE report. `benchmarks/go.mod` gains the `toolchain go1.27.3` line.
  - `releasegate` has an eighth check: the section must carry vulncheck's clean `STATEMENT:` line for every module, or a
    `VULNCHECK EXCEPTION` blockquote. It refuses a perfgate line marked `NOT RELEASE EVIDENCE`, and lists every check
    that did not pass, by name, with its reason.
  - `RELEASING.md` puts the steps in the order they must run (the gate last), with `GOWORK=off` in every command.
    It identifies each line to paste by how it starts, not as "the last line" (`go run` adds `exit status N` after a
    tool that exits non-zero), and says what to do on a FAIL or INCONCLUSIVE perfgate verdict.
- The `gpu` package doc says the module is frozen for fixes and which part of its exported surface is maintained: the
  63 names the four GPU backends use. The other 170 are kept exported and unmaintained; the lists are in
  `docs/gpu-exported-names-2026-11-10/`. No code changes in `gpu`.

### Added

- `bm25.Index.TopKFilter(tokens, k, allow)`: `TopK` restricted to documents `allow` admits. It keeps WAND pruning, never
  scores a rejected document, and returns exactly what score-everything-then-filter returns (IDF stays whole-corpus).

## [1.76.0] — 2026-10-26

`perfgate` VERDICT: PASS — no regression vs v1.75.0 above each shape's floor — 11/47 shapes resolve the 5.0% class

sensitivity: 11/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 6d95b81 vs v1.75.0, 2026-10-26, under the timing lock, Go 1.27.3, load 0.00 a minute in.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 6d95b81 (2026-10-27T02:30:49Z). nobara (linux/amd64), Go 1.27.3 (GOTOOLCHAIN=go1.27.3).

The vision and audio towers moved into goinfer, which maintains them. This release marks them deprecated; it changes no code.

### Deprecated

- `vision` and `audio` carry a `Deprecated:` notice and stay as they were at v1.75.0. `vision` is in the Hard tier and
  remains until a v2; `audio` is removed in the next minor release. Code that imports either keeps building; staticcheck's
  SA1019 points at the notice.
- `gpu/qwencuda`, `gpu/qwenmetal`, `gpu/visioncuda`, `gpu/visionmetal` and `gpu/webgpu` are retired: no further tags.
  Their existing tags keep resolving.

### Changed

- The `gpu` device module is frozen on v0.35.x, fixes only, for `gpu/anncuda`, `gpu/annmetal`, `gpu/enccuda` and
  `gpu/encmetal`, which no longer track the newest root tag.

## [1.75.0] — 2026-10-24

This section was written with v1.76.0; v1.75.0 was tagged without one.

### Added

- **`embed`: `GGUFFile.Q5KRaw` and `GGUFFile.Q6KRaw`.** These are `Q4KRaw` for tensors stored as Q5_K (176 bytes per 256 elements)
  and Q6_K (210 bytes per 256 elements). Each returns the raw ggml blocks, aliasing the file mapping, for a consumer that multiplies
  them natively instead of dequantizing (goinfer's Metal q4k lane, KS-O1). Checked against `RowDequantizer` on every Q5_K and Q6_K
  tensor of Phi-3 mini q4 and Qwen2.5-Coder-0.5B q4_k_m.

## [1.74.0] — 2026-10-23

`perfgate` VERDICT: PASS — no regression vs v1.73.0 above each shape's floor — 9/47 shapes resolve the 5.0% class

sensitivity: 9/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), fddeb97 vs v1.73.0, 2026-10-23, under the timing lock, Go 1.27.3, load 1.7 a minute in. A first run read INCONCLUSIVE: one shape (K768_N200000) did not reproduce on its second measurement, and this release changes nothing in `linalg`.

STATEMENT: no reachable vulnerabilities in 16/16 modules at fddeb97 (2026-10-24T02:00:08Z). nobara (linux/amd64), Go 1.27.3 (GOTOOLCHAIN=go1.27.3).

The vision towers read their projection weights straight from the checkpoint file instead of copying them, which takes a
3B tower's Go heap from 2.5 GB to 10 MB. Outputs are bit-identical.

### Added

- **`vision`: `Close` on `Qwen3VisionEncoder`, `GlmOcrVisionEncoder`, `PixtralVisionEncoder`, `Gemma4Encoder` and
  `Siglip2NaFlexEncoder`.** Each releases the checkpoint mapping its weights now read from (below); a forward after `Close`
  returns an error. `Encoder.Close` and `QwenVisionEncoder.Close` do the same besides releasing a resident backend.

- **`gpu` (CUDA): `Queue.LaunchDirect` and `Device.BindCurrentThread`** (shipped in `gpu/v0.34.0`). A launch issued from the caller's own locked,
  bound thread: one `cuLaunchKernel`, with the arguments packed into pooled storage, instead of a hand-off to gocudrv's
  executor thread and back. Same kernels and arguments as `Launch`, so outputs are unchanged.
  - A `Pipeline` carries its `CUfunction`, read from gocudrv by reflection at creation, so function attributes set through
    gocudrv still apply. If the field cannot be read, `LaunchDirect` takes `Launch`'s path, and `TestCUDA_launchDirect`
    fails on that.
  - The caller owns lifetime: no gocudrv lock is taken, so the module, stream and buffers stay open until the launch completes.
  - RTX 2070 SUPER, driver 595.91.07, in goinfer's resident decode: host cost a launch 10.4 → 2.3 µs; Qwen2.5-Coder-0.5B
    decode 345 → 521 tok/s and gemma3-1b 197 → 291 tok/s, byte-equal logits.

### Changed

- **`vision`: the towers hold their projection weights in the checkpoint mapping instead of copying them (MEM4(a)).** A
  bf16 or f16 weight is wrapped with `linalg.WrapBF16` / `WrapF16`, an f32 one with `WrapF32`, over the safetensors mapping,
  which the encoder keeps open until `Close`. Outputs are bit-identical to the copying load (widening is exact), on every
  tower's tiny fixture and on a bf16 copy of each. `quant=true` still quantizes from a copy, and a tower built from a caller's
  `TensorSource` still copies.
  - Qwen2.5-VL-3B's tower: Go heap after load 2,551.7 → 9.6 MiB (its projections are 2,543 MiB as f32).
  - Speed on arm64 (M1 Pro, CPU tower forward, in-process A/B): 16-bit/f32 time median 0.9666 on Qwen2.5-VL-3B (1,408
    patches) and 0.9935 on Gemma-3-4B's SigLIP, features equal.
  - The exports (`Weights`, `QwenGPUWeights`) hand out a 16-bit weight's exact f32 widening as a fresh slice, so a device
    upload's bytes do not change.
  - The owner of an encoder now Closes it to release the mapping; one dropped without `Close` keeps its mapping until the
    process exits (`embed.SafetensorsFile`'s contract).

## [1.73.0] — 2026-10-23

`perfgate` VERDICT: PASS — no regression vs v1.72.0 above each shape's floor — 10/47 shapes resolve the 5.0% class

sensitivity: 10/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 7e3bd85 vs v1.72.0, 2026-10-23, under the timing lock, start load 0.58. perfgate's instrument has no `MatmulBTQ8` benchmark, so it does not measure this release's change; `BenchmarkQ8SpanBlock` does (aikit #10).

STATEMENT: no reachable vulnerabilities in 16/16 modules at 7e3bd85 (2026-10-23T18:19:08Z). nobara (linux/amd64), Go 1.27.3 (GOTOOLCHAIN=go1.27.3).

The weight-only int8 matmul is several times faster at long prefill on amd64. Outputs are bit-identical.

### Changed

- **`MatmulBTQ8` / `MatmulBTQ8Into` off arm64: column-blocked once the activation block outgrows cache.** The span ran one
  output column at a time, so each column re-read the whole activation block `a[M,K]`. For a 2048-row prefill pass that
  is 32–117 MB per column, and the matmul was DRAM-bound (97% of goinfer's Command-R7B CPU-reference prefill). Past
  M·K = 2 Mi floats (an 8 MB block), it now widens sixteen weight rows at a time and walks each activation row against
  the block. At or below that, it keeps the column form, which measured faster while the block stays in cache.
  - Each output is the same `dotF32(a_i, widen(b_j))·s_j` on the same values, so the result is bit-identical. The tests
    hold it raw-bit against the column form over prefill shapes, block and widen tails, on AVX2, `aikit_noavx2` and the
    generic kernels.
  - Ryzen 7 3700X, 16 workers, column → blocked: 3.2× gate/up (4096→14336), 5.6× down (14336→4096) and 3.3× q/o
    (4096→4096) at M=2048; 3.1× down at M=512.
  - At or below the line (decode, M=1, and every decoder shape up to M=128) the column code runs unchanged, with its
    one-row scratch; past it the pooled per-worker scratch is sixteen widened rows (1 MB at most; 256 KB at K=4096).
  - End to end in goinfer, Command-R7B's int8 CPU prefill at K=1024 went from 184 s to 92 s, bitwise equal logits.
  - arm64's eight-column span is unchanged.

## [1.72.0] — 2026-10-22

`perfgate` VERDICT: PASS — no regression vs v1.71.0 above each shape's floor — 36/49 shapes resolve the 5.0% class

sensitivity: 36/49 shapes have a floor ≤ 5.0% (the class this gate targets). MacBook Pro (M1 Pro, darwin/arm64), c0bee06 vs v1.71.0, 2026-10-22, under the timing lock. perfgate measures only `linalg` kernels, which this release does not change.

STATEMENT: no reachable vulnerabilities in 16/16 modules at c0bee06 (2026-10-22T14:51:30Z). nobara (linux/amd64), Go 1.27.3 (GOTOOLCHAIN=go1.27.3).

A tower can drop its encoder blocks from the host once a device holds them. Outputs are bit-identical.

### Added

- **`ReleaseBlocks` and `BlocksReleased` on the Qwen3.5/Qwen3-VL (`LoadQwen3VisionEncoder`, `LoadQwen3VisionEncoderMMProj`),
  GLM-OCR, Qwen2.5-VL and Gemma 4 vision towers.** A caller that has copied a tower's encoder blocks to a device drops the
  host copy; the next host forward or weight export (`Weights`, `GPUWeights`) reloads them by running the same loader again,
  so the values are the same, and SigLIP's head-only load already had this shape. A tower built from a caller's
  `TensorSource` (`LoadQwen3VisionEncoderFrom`) cannot reopen it, so its `ReleaseBlocks` refuses and the blocks stay.
  `ReleaseBlocks` must not run concurrently with a forward or an export. Bit-identical: the forward after a release equals
  the one before, on each tower's tiny fixture (goinfer's MEM4(b), gate TWR-G1).

### Changed

- `go.mod`: `toolchain go1.27.3`. The Go 1.27.2 standard library carries GO-2026-6809 (crypto/x509), fixed in 1.27.3,
  which govulncheck finds reachable from the benchmarks. CI's setup-go reads the toolchain line; a consumer's build ignores
  it.

## [1.71.0] — 2026-10-18

`perfgate` VERDICT: PASS — no regression vs v1.70.2 above each shape's floor — 11/47 shapes resolve the 5.0% class

sensitivity: 11/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 8ba2b3c vs v1.70.2, 2026-10-17, under the timing lock. perfgate measures only `linalg` kernels, which this release does not change; BM25 `Build` was measured separately (below). Commits after 8ba2b3c change documentation and tests only.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 8ba2b3c (2026-10-18T01:19:58Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

A memory release: tables and indexes that were copied onto the heap are now read from their files' mappings, and
two indexes gain a mappable on-disk form. Outputs are bit-identical except where an entry says otherwise. Measurements
and gates: `docs/internal/task-memory-campaign.md`.

### Added

- **`bm25.Builder`** (`NewBuilder`, `Add`, `N`, `Build`): builds an index one document at a time, so a build holds the
  index plus one document instead of the whole tokenized corpus. Same result as `bm25.Build`, which now uses it. A
  build allocates 4.4× the finished index, and `Builder.Add` + `Build` takes the same time as `Build` (1.000× on a
  100,000-chunk corpus, nobara).
- **A saved BM25 index:** `(*Index).WriteTo`, `bm25.ReadIndex`, `bm25.LoadIndexMmap` and `(*Index).Close`.
  `LoadIndexMmap` reads the postings from the mapping without copying (a 20,000-document index adds 0.66 MiB of heap
  for 14.2 MiB of postings). Loads validate the file and return `bm25.ErrFormat` for a bad one. Format version 1; a
  later version keeps reading it. `bm25.ErrFormat`'s message now reads "malformed or unsupported serialized data".
- **`encoder.LoadBERTWithOptions`, `encoder.LoadGTEWithOptions`, `encoder.LoadOptions`, `encoder.WordEmbPrecision`**
  (`WordEmbNative`, `WordEmbF16`, `WordEmbInt8`): how the word-embedding table is held. See the Changed entry for the
  default. The opt-in heap tables, cosine of each output embedding against f32 (minimum over each fixture's texts):

  | fixture | f16 | int8 | table f32 → f16 → int8 |
  |---|---|---|---|
  | all-MiniLM-L6-v2 | 1.0000000 | 0.9999251 | 44.7 → 22.4 → 11.3 MiB |
  | cross-encoder trunk | 1.0000000 | 0.9999970 | 44.7 → 22.4 → 11.3 MiB |
  | SPLADE trunk | 1.0000000 | 0.9999894 | 89.4 → 44.7 → 22.5 MiB |
  | arctic-embed-m-v2.0 (GTE) | 1.0000000 | 0.9999587 | 732.6 → 366.3 → 184.1 MiB |

  For an F32 checkpoint the default table is already a mapped view, so an opt-in heap table adds heap rather than
  saving it.
- **`embed.Tensor.Uint16s`:** an F16/BF16 tensor's raw 16-bit patterns as a view into the file (an error when the data
  is not 2-byte aligned).
- **`embed.LoadFromFSHeap`** and **`(*embed.StaticModel).Close`** (see the Model2Vec entry).
- **`(*encoder.WeightsQ8).Close`** (see the Q8 entry).
- **`(*audio.WhisperEncoder).Close`, `(*audio.VoxtralAudio).Close`, `(*audio.QwenASREncoder).Close`:** the encoders hold
  the checkpoint their F32 weights are views into, and `Close` releases it; a forward after `Close` returns an error.
  `LoadVoxtralAudio` now maps the checkpoint once instead of twice.
- **`ann.MappedBackend`:** an optional extension of the GPU backend seam. On a `LoadFlatI8Mmap` index, `EnableGPU` lets
  a unified-memory backend read the int8 codes from the mapping instead of copying them. `gpu/annmetal` v0.2.0
  implements it: `EnableGPU` on a 100,000 × 256 mapped index adds 0.45 MiB of process footprint, against 49.3 MiB
  copied. annmetal also reuses its batch scratch across `ScoreBatch`/`TopKBatch` calls. It remains opt-in (import the
  package and call `EnableGPU`).

### Changed

- **`embed.LoadFromFS` memory-maps a Model2Vec model on disk** (an `os.DirFS`; `embed.FS` and `fstest.MapFS` are still
  read onto the heap). Outputs are bit-identical. Peak heap falls 5.8×. Time to first result on the embedded-corpus
  example went down: 0.74× on an M1 Pro, 0.71× and 0.68× on nobara (linux/amd64). `LoadFromFSHeap` keeps the heap read.
  A mapped model holds its mapping until `Close`, so a process that loads and drops models repeatedly should `Close`
  each one.
- **BERT/GTE word embeddings stay in the checkpoint's precision, read from the mapping** (`WordEmbNative`, the
  default). An F32 table is a mapped view, as before. An F16 or BF16 table is now a mapped 16-bit view, widened one
  row per token, where it used to be widened whole onto the heap; outputs are bit-identical (minilm as F16/BF16: 43.3
  MiB of heap after load, against 88.0 MiB). Misaligned 16-bit data falls back to the widened copy. SPLADE keeps an
  f32 table.
- **HNSW blob format v5:** the graph is stored as CSR (per-node offsets, per-list offsets, one id array), and
  `LoadHNSWMmap` reads it, and the int8 scales, from the mapping. A mapped load of a 50,000-vector int8 index adds
  0.001 MiB of heap, against 6.9 MiB from v4. **v4 blobs still load**, through either loader; saving writes v5. Search
  results are unchanged, and queries on a loaded index measured ~5% faster.
- **`encoder.ModelQ8` reads its word embeddings from the checkpoint mapping** instead of a heap copy: heap after
  `LoadQ8` 200.0 → 110.5 MiB, and peak RSS during the load on nobara 153.0 MiB. `(*ModelQ8).Close`, a no-op before,
  now releases the mapping, so the model must not be used after it.
- **SPLADE** computes the vocabulary logits 32 rows at a time instead of all at once: a 512-token `Expand` allocates
  7.0 MiB instead of 89.4 MiB.
- **BM25 keeps its postings in one arena:** a built index is 20% smaller. `Build` time, v1.70.2 → v1.71.0 on nobara,
  15 paired rounds: 1,698 → 1,731 ms on a 100,000-chunk corpus (1.026×), 83.8 → 82.6 ms on aikit's own tree (1.030×,
  median of the paired ratios). Record: `docs/internal/memory-campaign-bm25-build-ab/`.
- **HNSW builds** make 2 allocations per `Add` instead of 69 (3 instead of 71 in int8 mode).
- **An mmap'd `embed.SafetensorsFile` is released by `Close` and nothing else.** Its finalizer is removed; it never ran
  for a file holding a tensor. A dropped file keeps its mapping until exit, and a view into it stays valid.

## [1.70.2] — 2026-10-15

`perfgate` VERDICT: PASS — no regression vs v1.70.1 above each shape's floor — 5/47 shapes resolve the 5.0% class

sensitivity: 5/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 60dc2d8 vs v1.70.1, 2026-10-15, under the timing lock.

> **Read this verdict for what it is.** It is weaker than the last three releases' (12/47): only 5 of the 47 shapes can see 5% in this run, so on the other 42 a green is evidence against a larger regression only. `linalg` changed only by the bounds check in the entry below, which perfgate has no shape for. The encoder change has no perfgate shape either; its speed was measured directly, A/B on both machines, in the entry below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 60dc2d8 (2026-10-15T14:37:41Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Fixed — a short destination slice could overrun the heap in `DequantizeRowInt8` and `WeightMat.Row`

`DequantizeRowInt8` and the int8 branch of `WeightMat.Row` widen through an AVX2/NEON kernel that writes `len(q)` floats at `&dst[0]` with
no bound of its own. Its only length check lived behind `-tags aikit_checks`, so a production build with `len(dst) < len(q)` wrote past
the slice. Both now check `len(dst) >= len(q)` (`>= cols` for `Row`, before any layout's kernel) in every build and panic with the kernel's
name, the way the matmul entry points already do. A caller that sized `dst` correctly sees no change. The int8 case is the only one that
reached an unbounded write; `DequantizeRowInt4` was already bounds-checked in Go. The new `TestDequantizeRowInt8_shortDstPanicsInEveryBuild`
runs in the default build (the tag-gated check it replaces could not have caught this in production).

### Changed — the encoder's pooled scratch is half the size: attention and MLP share one slab

Every per-forward buffer in the encoder's pooled scratch belongs to exactly one phase of a layer, attention or MLP, and nothing written in one
phase is read in the other. The residual `h` is the only state that crosses, and it is not in the scratch. Each buffer used to get its own
storage, so the scratch was the sum of the two phases. Now both phases are carved out of one slab from offset 0, and the scratch is the larger
phase. Separately, a model no longer carries buffers it never reads: `qkv` on BERT, and `gate` on every GELU and GeGLU model. Measured on the
encoder benchmarks (M1 Pro, MiB the forward requests; pinned memory is about 1.25 times this from the pool's growth headroom):

| benchmark | v1.70.1 | now | change |
|---|--:|--:|--:|
| `BERT_embed` (MiniLM) | 1.54 | 0.49 | −68% |
| `GTEEncode/L512` | 54.8 | 27.1 | −50% |
| `EncodeBatch_rerankN50`, all workers | 169 | 89 | −47% |
| `Encode_singleLong` (L=512) | 39.0 | 25.5 | −35% |
| `Q8Encode/w256` | 30.0 | 19.6 | −35% |

The last two stop short of half because of storage the slab leaves alone on purpose: the head-parallel worker sets (12 MiB at L=512 on 8
cores) and q8's weight-dequant buffer, which every q8 matmul uses in both phases. No arithmetic changed, so every encoder output is
**bit-identical**, and the goldens are unchanged at the raw-bit level. The property the aliasing rests on is now a gate.
`TestScratchPhases_poisonedBoundaryIsInert` overwrites every phase-scoped buffer at each phase boundary, with NaN and then 1e4, and requires
each forward to stay bit-identical to a fresh-scratch reference. It runs on synthetic models, so it runs in CI, and covers every forward
(nomic mixed SwiGLU/MoE/GELU, q8, BERT, GTE, CLS-only, batched), serial and head-parallel. Three planted cross-phase reads each turn it red.

**Latency, measured** (10 interleaved rounds against the previous layout): M1 Pro flat on every benchmark (geomean −0.45%). 3700X geomean
−0.37%, with `Encode_singleLong` −1.1% and `GTEEncode/L16` and `/L512` −0.9% and −0.7%, and **one regression: `GTEEncode/L128` +1.25%**
(a focused 15-round rerun). About a third of that already appears with no layout change, and it does not move with view alignment. It is
accepted for the halved footprint, and recorded here rather than claimed away. `Backend.MatmulBT` and `Q8Backend` now document a no-retention
contract: their host slices are pooled scratch views and must not be touched, or keyed on, after the call returns. `encmetal` and `enccuda`
already comply. Details: [`docs/internal/archive/task-encoder-scratch-aliasing.md`](docs/internal/archive/task-encoder-scratch-aliasing.md).

## [1.70.1] — 2026-10-11

`perfgate` VERDICT: PASS — no regression vs v1.70.0 above each shape's floor — 12/47 shapes resolve the 5.0% class

sensitivity: 12/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), eda6d2e vs v1.70.0, 2026-10-11, under the timing lock.

> **Read this verdict for what it is.** The change is an arm64 assembly routine, which this amd64 box cannot run: the verdict says no amd64 `linalg` shape moved, and nothing about arm64. The arm64 reading is the M1 Pro's, below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at eda6d2e (2026-10-12T04:46:34Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Changed — arm64 widens bf16 weights with NEON

The 16-bit `WeightMat` (v1.70.0) widened bf16 to f32 with a scalar loop on every architecture but amd64. arm64 now has `cvtBF16ToF32x8NEON`
(`SHLL` / `SHLL2`, sixteen elements per iteration), the twin of the AVX2 widen. The result is unchanged bit for bit: `TestWidenBF16_exhaustive`
runs all 65,536 patterns from every start offset 0 to 7, `TestWidenBF16_everyLengthAndNoOverrun` every length to 70 with sentinels either side
of dst, on amd64 natively and on arm64 under qemu-user (where `TestWeightMat_half16_bitIdenticalToF32` and its parallel twin also pass); a
planted wrong encoding turns the exhaustive test red. **Measured on an M1 Pro** (16 GB, by day at load 2.0 to 2.5, so exploratory, not a graded number; the two kernel arms ran as
consecutive blocks, not interleaved): the 32 x 4096 tile widens in a median **7.26 us against the scalar loop's 56.4 us (7.76 times;
36.1 GB/s against 4.65 GB/s; the ranges do not overlap)**. Served by goinfer (`qwen2.5-0.5b-instruct`, bf16 safetensors, `--backend cpu`,
temperature 0, 128 tokens, three rounds with the arm order rotated): `--quant bf16` decodes **36.4 tok/s with this widen against 19.5 on
v1.70.0 (1.86 times) and 12.9 for f32 (2.82 times, at 0.35 of f32's resident memory: 1,562 MB against 4,412 MB)**; the greedy reply is
byte-equal across all three arms and all nine runs. Record: goinfer `docs/measurements/bf16-neon-widen-2026-10-11.md`.

## [1.70.0] — 2026-10-11

`perfgate` VERDICT: PASS — no regression vs v1.69.0 above each shape's floor — 12/47 shapes resolve the 5.0% class

sensitivity: 12/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), b545f56 vs v1.69.0, 2026-10-11, under the timing lock.

> **Read this verdict for what it is.** This release adds a `WeightMat` kind and one dispatch case per method; no existing kind's kernel changed, so the verdict says the existing shapes did not move. 35 of the 47 shapes cannot see 5% in this run, and perfgate has no 16-bit shape (the kind's own timing is in the entry below).

STATEMENT: no reachable vulnerabilities in 16/16 modules at b545f56 (2026-10-12T03:08:12Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Added — a 16-bit `WeightMat`: bf16 or binary16 weights held at half f32's bytes, widened a tile at a time

- `linalg.WrapBF16(u, rows, cols)` and `linalg.WrapF16` wrap raw bit patterns without copying; `linalg.QuantizeBF16(w, rows, cols)` and `linalg.QuantizeF16` round an f32 matrix to the kind; `(*WeightMat).Half16()` returns the stored bits and which format they are (`ok` is false for every other kind); `linalg.F32ToBF16` and `linalg.BF16ToF32` convert one value (round to nearest even, a NaN stays a NaN; widening is exact). `WeightMat.Kind()` reads `"bf16"` or `"f16"`.
- The matmul (`MatmulBT`, `MatmulBTInto`) widens a tile of 32 weight rows into a scratch buffer and runs the same blocked f32 kernel over it, so every output is **bit-identical to `MatmulBT` over the widened f32 weights** (`TestWeightMat_half16_bitIdenticalToF32` and its parallel twin, `linalg/weightmat_half16_test.go`). `Row` widens a row; `F32()` reports `!ok` for this kind, as for the quantized ones. CPU only: an accelerator dispatches through `Half16`.
- **Measured** (nobara, a 4096x2048 matrix, M=1): bf16 1.24 ms against f32's 1.39 ms, because half the bytes cross the memory bus; the widen is AVX2 on amd64 (`VPMOVZXWD` + `VPSLLD`, eight per instruction), scalar elsewhere (arm64 has no NEON form yet, so a Mac pays a scalar widen per tile). binary16 widens through `F16ToF32Slice`.
- Additive: nothing existing changes, and no existing kind's matmul takes a new branch. goinfer's `Options.Quant "bf16"` / `"f16"` is the first user.

## [1.69.0] — 2026-10-11

`perfgate` VERDICT: PASS — no regression vs v1.68.0 above each shape's floor — 12/47 shapes resolve the 5.0% class

sensitivity: 12/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 05dba33 vs v1.68.0, 2026-10-11, under the timing lock.

> **Read this verdict for what it is.** This release adds an `audio` hook and changes no `linalg` code, so the verdict says `linalg` did not move; 35 of the 47 shapes cannot see 5% in this run, and perfgate has no audio shape.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 05dba33 (2026-10-11T22:25:12Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Added — a device hook for the Whisper-style audio encoder

- `audio.WhisperDevice` (`Forward(feats) ([]float32, error)`, `Close() error`), `(*WhisperEncoder).SetDevice(d)` and `(*WhisperEncoder).Weights()` returning `audio.WhisperWeights` / `audio.WhisperLayerWeights`: a read-only view of the loaded tensors (the two Conv1d stems, the positions, every layer, the final LayerNorm, and the LayerNorm epsilon) for a backend to upload, and the one place it plugs the whole encoder in. Whisper's encoder and Voxtral's audio tower are both `WhisperEncoder`, so one device moves both. With a device set, `Forward` returns the device's result (after the same input-length check); a planted defect (`SetDefectForTest`) still runs the CPU computation. `SetDevice(nil)` returns to the CPU.
- Additive: nothing existing changes, and with no device set `Forward` is byte-for-byte the v1.68.0 computation. goinfer's CUDA encoder is the first user: `whisper-small`'s 30 s window 1.74 s to 0.13 s (13.6 times) and Voxtral-Mini's tower 8.84 s to 0.75 s (11.9 times), float32, per-position cosine against the CPU encoder at least 0.99999999.

## [1.68.0] — 2026-10-11

`perfgate` VERDICT: PASS — no regression vs v1.67.1 above each shape's floor — 14/47 shapes resolve the 5.0% class

sensitivity: 14/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), a077a2e vs v1.67.1, 2026-10-11, under the timing lock.

> **Read this verdict for what it is.** No `linalg` shape regressed above its floor, and 33 of the 47 shapes cannot see 5% in this run. This release changes `audio/` only, and perfgate has no audio shape: the verdict says `linalg` did not move, not that the encoder got faster. The speed is measured directly, in the entry below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at a077a2e (2026-10-11T18:42:30Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Changed — the Whisper-style audio encoder (Whisper, and Voxtral's tower) is 6 to 7.5 times faster on the CPU

- `WhisperEncoder.Forward` (`audio/whisper_encoder.go`) ran its attention softmax as float64 `math.Exp` over one row at a time on one goroutine, and its GELU as float64 `math.Erf`. In a profile of `whisper-small` those were 20% and 5% of the CPU samples and most of the wall time: the matrix multiplies were already spread over every core, the softmax was not. It now uses `linalg.SoftmaxRowScaledContractInto` (the scale and the row softmax in one contract kernel) with the rows of a head spread over the cores, and `linalg.GELUContractInto` over the cores in chunks; one score block is reused across heads and layers. The planted tanh-GELU defect keeps its scalar form.
- **Measured** (same box, idle, old build against new in alternating rounds, one 10 s synthetic window): `whisper-small`, one 30 s window, **12.55 s to 1.68 s** (7.5 times; rounds 12.42 to 12.65 against 1.66 to 1.70); Voxtral-Mini's tower for one window **53.9 s to 8.8 s** (6.1 times; 53.84 to 53.89 against 8.81 to 8.84). In goinfer the 73-clip LibriSpeech Whisper run went from 1,088 s to about 5 minutes.
- **Not bit-identical to v1.67.1**, and not meant to be: the contracted f32 exp differs from float64 `math.Exp` in the last bits of an f32. Held against transformers float32, the new encoder is slightly closer: `whisper-small`, worst per-frame cosine 0.999999995 to 0.999999998 (max |diff| 1.49e-3 to 8.31e-4) on the LibriSpeech clip with the reference's features, 0.999999935 to 0.999999957 on 25 s of synthetic signal; the tiny fixture reads 1.000000000 and 0.999999999 as before, with all seven planted defects still red. goinfer's greedy transcripts of 73 clips are byte-equal to transformers' and to its own previous ones on 73 of 73, and Voxtral served on the CPU is byte-equal to transformers' reference at float32 on a 5.9 s and a 36 s clip, with int4 at 0 word edits against float32.
- `parallelRows` (unexported) and the record `TestEncoderSpeed_record` (skipped unless asked) are new; `TestParallelRows_coversEveryIndexOnce` and `TestWhisperGeluInto_isTheKernelAndKeepsTheDefect` hold the helpers.
- **Not changed here:** Qwen3-ASR's encoder (`audio/qwen3asr_encoder.go`) and Gemma 4's audio tower (`audio/gemma4_encoder.go`) carry the same scalar softmax; Qwen3-ASR does not pad to 30 s (about 1.4 s a clip), and the Gemma 4 tower was not measured.

## [1.67.1] — 2026-10-10

`perfgate` VERDICT: PASS — no regression vs v1.67.0 above each shape's floor — 7/47 shapes resolve the 5.0% class

sensitivity: 7/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 3f4f061 vs v1.67.0, 2026-10-10, under the timing lock. **This is the second run.** The first returned
`VERDICT: INCONCLUSIVE — 1 regression(s) did not reproduce on a second measurement`: `BenchmarkAttendTileFused_expKind/np2048/f64math`, +4.94% against a floor of ±4.78%, a benchmark of the attention exp
kernels that this change does not touch; the second measurement did not reproduce it, and the re-run is the PASS above.

> **Read this verdict for what it is.** No shape regressed above its floor, and 40 of the 47 shapes cannot see 5% in this run. The shapes that matter here, `BenchmarkQuantizeRowInt8/dispatched/K1536` and `K8960`,
> are among those: floors of ±22% and ±19%, read -10.4% and +12.5%, both flat. They are 0.5 µs and 2 µs calls and perfgate cannot resolve a branch in front of them. The question was therefore also measured directly,
> interleaved in one session on the same box (exploratory, not a gate): `BenchmarkQuantizeRowInt8/dispatched`, v1.67.0 against this tree, six alternating rounds of three samples. K1536: 502.1 ns against 501.8 ns
> (ratio of medians 0.9994); K8960: 1979.5 ns against 1976.5 ns (0.9985); per-round differences between -2.6% and +1.3%, four rounds down and two up in both. No speedup is claimed and no cost was found.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 3f4f061 (2026-10-11T03:56:17Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Fixed — the amd64 activation quantizer ran its AVX2 kernels on every CPU

- `maxAbsF32` and `quantizeRowScaled` (`linalg/quant_act_amd64.go`) called `maxAbsF32AVX2` and `quantizeF32AVX2` on the 8-aligned prefix of every row with no CPU check. `quantizeRowInt8Core` runs before every W8A8 and
  W4A8 matmul and GEMV, so on an amd64 CPU without AVX2, or an OS that does not save YMM state, the first quantized forward was an illegal instruction, against `linalg/doc.go`'s promise of a scalar fallback.
  Both functions now take the scalar passes when `hasAVX2` is false (`maxAbsF32Scalar`, `quantizeRowScaledScalar`, the oracles the kernels are held to). **On an AVX2 CPU the output is unchanged to the bit.**
  v1.67.0 had closed the same gap in the int4 weight quantizer and the `embed` dequantizers and named this one as not changed.
- **Every amd64 kernel was audited by call path**: all 35 `TEXT` symbols in the 21 `*_amd64.s` files, with every Go caller and the CPU flag on the way to it (and `cpuid` and `xgetbv`, which only the detection functions
  call). This was the only symbol reached unguarded. The split-half W4A8 kernels have no check in their callers by design: a split-half weight can only be built through constructors that test `splitHalfUsable()`
  (`hasAVX2 && !hasAVX512VNNIVL`). `embed`'s two kernels branch on `golang.org/x/sys/cpu`'s `HasAVX2`, which includes the OS state check.
- **One guard was weaker than its kernel needs.** `widenF16` branched on `hasF16C`, a CPUID bit alone, in front of `VCVTPH2PS` on YMM, a VEX instruction that also needs the OS to save YMM state. `detectF16C` now
  includes that check (`osSavesYMM`, the XCR0 test `detectAVX2` already made). A CPU with F16C and AVX but no AVX2 (Ivy Bridge) still takes the kernel.
- **How it was found and proved.** The `linalg` and `embed` test binaries (`go test -c`) were run under Intel SDE with a pre-AVX model: `sde64 -nhm -- ./linalg.test -test.v`. Without the check the run dies at the 15th test
  (`TestActGroup_wholeRowGroupIsThePerRowKernel`) in `maxAbsF32AVX2`: `SDE-ERROR: Executed instruction not valid for specified chip (NEHALEM)`. With it, `linalg` under `-nhm` is 143 passed, 44 skipped, 0 failed, `embed`
  83 passed, 12 skipped, 0 failed, and `linalg` under `-ivb` (AVX and F16C, no AVX2) is 143 passed, 44 skipped, 0 failed. The same binary under `-hsw` fails only `TestFMAPeakAMD64_empirical`, a timing test that is
  not meaningful under emulation. Setting `hasAVX2 = false` in a test cannot show this: the kernel and the scalar give the same bytes, so such a test passes with or without the check. The `aikit_noavx2` build tag
  has the same property.
- Tests: `TestQuantizeRowInt8_withoutAVX2` (the bytes-equal half; its comment says what it cannot show); `TestQuantActAVX2Kernels_matchScalar`, `TestQuantActAVX2Kernels_adversarialInfDoesNotFlipSign` and
  `TestQuantizeInt4Block_matchesScalar` call kernels directly and now skip where the CPU cannot run them (the last was v1.67.0's, and was the second test to die under `-nhm`).
- Not changed here: `quantizeF32AVX2` builds three constants through a general register (legacy-SSE moves under dirty YMM state); and what any kernel computes.

## [1.67.0] — 2026-10-10

`perfgate` VERDICT: PASS — no regression vs v1.66.0 above each shape's floor — 14/47 shapes resolve the 5.0% class

sensitivity: 14/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), c7975b2 vs v1.66.0, 2026-10-10, under the timing lock.

> **Read this verdict for what it is.** No shape regressed above its floor, and 33 of the 47 shapes cannot see 5% in this run. The one `linalg/` change in this release is a CPU check in front of the int4 weight quantizer's
> AVX2 kernel, which no perfgate shape benchmarks; perfgate does not cover `embed`, where the dequantizer kernels are. They are measured in the entry below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at c7975b2 (2026-10-11T02:59:42Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Changed — the Q4_K and Q6_K GGUF dequantizers are vectorized on arm64 and amd64 (goinfer's `.giw` transcode, T8)

- `dequantQ4KBlock` and `dequantQ6KBlock`, which every read of a Q4_K or Q6_K GGUF tensor goes through, write a
  super-block's 256 weights through a vector kernel: NEON on arm64, AVX2 on amd64 when the CPU has it
  (`golang.org/x/sys/cpu`). The block's prologue (the half-floats, the scales, their products) stays in Go and is the
  scalar's arithmetic (`q4kBlockScales`, `q6kBlockScales`). The scalar bodies are kept as `dequantQ4KBlockScalar` and
  `dequantQ6KBlockScalar`: the oracles, and the path on every other architecture and on an amd64 CPU without AVX2.
  **The weights do not change.**
- Q4_K: `d*scale*nibble - dmin*min`. Go's arm64 code is a multiply and then a subtract fused with `dmin*min`; its
  amd64 code is a multiply and a subtract. Each kernel follows its own architecture's scalar. Both products are exact
  in float32, so the two architectures give the same finite weights; they can differ only in which NaN comes out of a
  non-finite `d` or `dmin`.
- Q6_K: `d*scale*(quant-32)`, one multiply per weight in the kernel, with the 6-bit quants assembled from `ql` and
  `qh` as bytes (NEON) or dwords (AVX2).
- Held to the scalar bit for bit by `TestDequantQ4KBlock_matchesScalar` and `TestDequantQ6KBlock_matchesScalar`: 20,000
  random blocks, every half-float as `d` (and as `dmin`), every byte value in every scale position, and every byte
  value of the quant bytes in every lane. `TestDequantQ4KBlock_realFile` and `TestDequantQ6KBlock_realFile` do the
  same over a GGUF named by `AIKIT_GGUF_ORACLE` and log a crc32 of every weight. On Qwen2.5-Coder 1.5B Q4_K_M: 169
  Q4_K tensors (1,345,388,544 weights, crc32 `a7454364`) and 29 Q6_K tensors (431,554,560 weights, `67f2a56d`), the
  same on arm64 (M1 Pro) and amd64 (Ryzen 7 3700X), both run natively. Planted kernel defects turn the tests red on
  both.
- These tests **skip on a CPU that runs no kernel**, where they would compare the scalar with itself. That is the
  case under Rosetta, which does not advertise AVX to the process unless `ROSETTA_ADVERTISE_AVX=1` is set.
- Measured as goinfer's single-thread transcode CPU of that GGUF to int4 (`GOMAXPROCS=1`, five interleaved pairs a
  step, identical output bytes): the Q4_K kernel takes it to 0.847 of v1.66.0's on the M1 Pro (3.20 to 2.71 s) and
  0.809 on the Ryzen (3.73 to 3.02 s); the Q6_K kernel takes that to 0.931 (2.74 to 2.56 s) and 0.864 (3.05 to
  2.63 s).
- `gguf_dequant_q4k_arm64.s` and `gguf_dequant_q6k_arm64.s` are written with the assembler's mnemonics, not raw
  instruction words.

### Fixed — the amd64 int4 quantizer kernel checks the CPU for AVX2

- v1.66.0's `QuantizeGroupInt4Row` reached its AVX2 kernel on every amd64 CPU. `int4GroupHasKernel` now requires
  `hasAVX2`, so a CPU without AVX2 takes the scalar body, as it did before v1.66.0
  (`TestQuantizeGroupInt4Row_withoutAVX2`).
- Not changed here: the activation quantizer (`maxAbsF32` and `quantizeRowScaled` on amd64) still calls its AVX2
  kernels without that check, as it has since it was vectorized.

## [1.66.0] — 2026-10-10

`perfgate` VERDICT: PASS — no regression vs v1.65.0 above each shape's floor — 15/47 shapes resolve the 5.0% class

sensitivity: 15/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 244a10e vs v1.65.0, 2026-10-10, under the timing lock.

> **Read this verdict for what it is.** No shape regressed above its floor, and 32 of the 47 shapes cannot see 5% in this run. perfgate's shapes are the matmul, GEMV and activation-quantizing kernels; none of them is a benchmark of
> `QuantizeGroupInt4Row`, the function this release vectorizes (a few use it to build their inputs), so the verdict says the release did not disturb them. The change itself is measured in the entry below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 244a10e (2026-10-10T23:34:25Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Changed — the int4 weight quantizer is vectorized on arm64 and amd64 (goinfer's `.giw` transcode, T4b)

- `QuantizeGroupInt4Row` (and `QuantizeGroupsInt4` / `QuantizeInt4`, which call it) quantizes a group through a vector
  kernel when the group starts on a byte boundary and is a whole number of kernel blocks: 16 weights on arm64 (NEON),
  8 on amd64 (AVX2). Every production group (32 or 64 wide) qualifies. Other groups, and other architectures, take the
  scalar body, which is kept as `quantizeGroupInt4RowScalar`, the oracle. **The output does not change.**
- Per group: the max is `maxAbsF32`'s (the activation quantizer's, exact); the scale and its inverse are the scalar's
  two float32 divisions; the kernel multiplies, rounds half away from zero, clamps to ±7, adds the bias and packs two
  nibbles to a byte. arm64 rounds with `FCVTAS`. amd64 has no ties-away mode: it truncates `y + copysign(h, y)` with
  `h = nextafter32(0.5, 0)`, as the activation quantizer does, and sets a finite positive product in [2^31, 2^63) to 7,
  the one place where an int32 conversion and the scalar's int64 one disagree.
- Held to the scalar byte for byte: `TestQuantizeInt4Block_matchesScalar` puts every float32 bit pattern through the
  kernel in every lane (`AIKIT_ROUND_EXHAUSTIVE=1`; a stride by default) and the conversion edges under ten inverses;
  `TestQuantizeGroupInt4Row_matchesReference` compares whole rows with both scalar references, now including scales
  around the subnormals. Run with the full sweeps natively on arm64 (M1 Pro) and amd64 (Ryzen 7 3700X), and on amd64
  under Rosetta. Four planted kernel defects each turn the tests red.
- Measured in one process, interleaved, 31 rounds of 9.2M normal weights at group 32 (a kernel microbenchmark:
  direction, not the transcode's size): the new path takes 0.094 of the scalar's time on the M1 Pro (6.23 to 0.59 ns a
  weight, faster in 31 of 31) and 0.097 on the Ryzen (7.2 to 0.70 ns, faster in 31 of 31, two passes).
- **A trap this found, in case it is met again.** The first AVX2 kernel built its constants as the activation
  quantizer does (`MOVL` to a general register, `MOVQ` to an XMM register, broadcast). Go assembles that `MOVQ` as a
  legacy-SSE instruction, and with the YMM upper halves already in use each one costs a state transition. Called once
  per 32-weight group, that kernel was correct and 1.77 times SLOWER than the scalar on the Ryzen (12.98 ns a weight),
  while Rosetta showed it faster. Its constants are now read from memory. `quantizeF32AVX2` has three such moves per
  call; it runs once per row, so the cost is small there, and it is not changed in this release.

## [1.65.0] — 2026-10-10

`perfgate` VERDICT: PASS — no regression vs v1.64.0 above each shape's floor — 15/47 shapes resolve the 5.0% class

sensitivity: 15/47 shapes have a floor ≤ 5.0% (the class this gate targets). nobara (Ryzen 7 3700X, linux/amd64), 395f5ba vs v1.64.0, 2026-10-10, under the timing lock.

> **Read this verdict for what it is.** No shape regressed above its floor, and 32 of the 47 shapes cannot see 5% in this run. perfgate's shapes are the matmul, GEMV and activation-quantizing kernels; none of them is a benchmark of
> `QuantizeGroupInt4Row`, the one function this release changes in `linalg` (a few use it to build their inputs), so the verdict says the release did not disturb them and says nothing about the change itself. That is measured in the entry below.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 395f5ba (2026-10-10T18:49:10Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2).

### Added — `embed.Tensor.SubF32Transposed` (goinfer's `.giw` transcode, T5)

- `Tensor.SubF32Transposed(start, rows, cols)`: reads the row-major `[rows, cols]` matrix that starts at element `start`
  and returns its transpose as a fresh `[]float32`, converting F32, BF16 or F16 on the way. Each element is converted as
  `SubF32` converts it, so the result is `SubF32(start, rows*cols)` transposed, bit for bit
  (`TestTensor_SubF32Transposed`: every dtype, shapes on and off the tile edge, a matrix that starts inside the tensor,
  NaN, Inf and subnormal halves, and the out-of-bounds errors).
- It works through 16×16 tiles held in a local buffer and writes the output in contiguous runs, where a plain transpose
  writes one element per output row. It is for a fused expert stack stored with its inner axes swapped (transformers
  4.57's `[E, H, 2I]`), read one expert at a time. Experimental, like `SubF32`.

### Changed — the int4 weight quantizer rounds without `math.Round` on amd64 (goinfer's `.giw` transcode, T4a)

- `QuantizeGroupInt4Row` (and `QuantizeGroupsInt4` / `QuantizeInt4`, which call it) rounds each scaled weight through
  `roundInt4`. On amd64 that is `int(f + math.Copysign(0.5, f))`; everywhere else it is `int(math.Round(f))`, as before.
  **The output does not change on any architecture**: the two agree on every one of the 2³² float32 bit patterns, NaN
  and the infinities included, checked on amd64 (nobara, and under Rosetta) and on arm64
  (`TestRoundInt4_matchesMathRound` with `AIKIT_ROUND_EXHAUSTIVE=1`; a stride of the same sweep runs by default).
- `TestQuantizeGroupInt4Row_matchesReference` holds the kernel to a reference written with `math.Round`, byte for byte:
  random rows at scales from 1e-6 to 1e6, all-zero, all-equal and one-outlier groups, signed zeros, subnormals,
  infinities and NaN, odd widths with the pad nibble's contract, and single-element groups over the float32s in [−8, 8].
- Why amd64 only, measured in one process, interleaved, 31 rounds of 9.2M normal weights (a kernel microbenchmark, so
  direction and not size): on amd64 (Ryzen 7 3700X) the new form takes 0.70× the time of `math.Round`, faster in 31 of
  31 rounds, in two passes. On arm64 (M1 Pro) it takes 1.007×, faster in 2 of 31, because `math.Round` is one
  instruction there. A third form, `if f < 0 { int(f - 0.5) } else { int(f + 0.5) }`, is slower than `math.Round` on
  both (1.16× on amd64, 1.78× on arm64): its branch follows the weights' signs.

## [1.64.0] — 2026-10-09

`perfgate` VERDICT: not run — nothing it benchmarks changed (no file under `linalg/` or `mmap/` differs from v1.63.0)

STATEMENT: no reachable vulnerabilities in 16/16 modules at c605ba6 (2026-10-10T04:30:42Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2: the submodules carry no toolchain line, so a bare run scans them with the box's Go 1.27.0 and reports the stdlib advisories fixed in 1.27.2), govulncheck v1.8.0.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only, and `git diff --stat v1.63.0..HEAD -- linalg/ mmap/` is empty. This release adds a file to `vision/` (and its
> test and tiny fixture), generalises the antialiased resize in `vision/bicubic.go` over its filter (bicubic unchanged), and
> splits SigLIP's block loop out of `forwardBlocks` (`runBlocks`, Gemma 3's tower unchanged; its parity test green).

### Added — SigLIP2's NaFlex tower and antialiased bilinear resizes in `vision` (goinfer S10, LFM2.5-VL)

- `LoadSiglip2NaFlexEncoder` / `Siglip2NaFlexEncoder.Forward`: SigLIP2's NaFlex vision tower (transformers'
  Siglip2VisionModel without its head), LFM2-VL's: a tile of any patch grid, embedded by a linear layer over each patch's
  (row, column, channel) vector plus the learned square position table resized to the tile's grid with antialiased
  bilinear interpolation, then SigLIP's blocks and post-layernorm. One tile per call (HF's batched padding with a key mask
  gives each tile the same rows). Reads a flat siglip2_vision_model config or a VL model's vision_config, the tensors bare,
  under `vision_tower.vision_model.` or under `model.vision_tower.vision_model.`. `ForwardStages` returns every stage.
- `PatchifyNaFlex`: a channels-first image to SigLIP2's patch rows, as HF's convert_image_to_patches lays them out.
- `ResizeBilinearAA`: torchvision's antialiased bilinear on uint8 RGB (bit-identical on the pinned sizes), beside
  `ResizeBicubicAA`; `ResizeBilinearAAFloat`: torch's `F.interpolate(bilinear, antialias=True)` on a float grid.
- Matches transformers at worst row cosine 0.999999950 over every stage of 23 tiles of the real LFM2.5-VL-1.6B (goinfer's
  G-S10l-b). Experimental tier.

## [1.63.0] — 2026-10-09

`perfgate` VERDICT: not run — nothing it benchmarks changed (no file under `linalg/` or `mmap/` differs from v1.62.0)

STATEMENT: no reachable vulnerabilities in 16/16 modules at 0f5a008 (2026-10-10T01:55:49Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2: the submodules carry no toolchain line, so a bare run scans them with the box's Go 1.27.0 and reports the stdlib advisories fixed in 1.27.2), govulncheck v1.8.0.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only, and `git diff --stat v1.62.0..HEAD -- linalg/ mmap/` is empty. This release adds one file to `vision/` (and its
> test and tiny fixture) and changes nothing else of consequence (the eight gpu backends' pins moved to v1.62.0 in the previous
> release's follow-up).

### Added — the Pixtral vision tower in `vision` (goinfer S10, Ministral 3)

- `LoadPixtralVisionEncoder` / `PixtralVisionEncoder.Forward`: Mistral 3's Pixtral tower (patch conv without bias, RMSNorm
  `ln_pre`, the 2-D RoPE whose rows take the even-indexed frequencies and columns the odd-indexed ones, pre-norm blocks with a
  SiLU-gated MLP), float32 on the CPU (or weight-quantized with `quant`). Several images run as one sequence under a
  block-diagonal mask; each comes out as its own patch rows, row-major. Reads a `Mistral3ForConditionalGeneration` save
  (`vision_tower.` prefix) or a nested one.
- `PixtralPatchify`: a channels-first image to the tower's patch rows and its patch grid.
- `ForwardStages`: every stage's output (the patch conv, `ln_pre`, each block), for a parity gate.
- Matches transformers at worst row cosine 0.999999994 over every stage on the real Ministral 3 3B (goinfer's G-S10m-b), and
  two images in one call are bit-identical to each alone. Experimental tier.

## [1.62.0] — 2026-10-09

`perfgate` VERDICT: not run — nothing it benchmarks changed (no file under `linalg/` or `mmap/` differs from v1.61.0)

STATEMENT: no reachable vulnerabilities in 16/16 modules at a93f507 (2026-10-10T01:35:09Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2: the submodules carry no toolchain line, so a bare run scans them with the box's Go 1.27.0 and reports the stdlib advisories fixed in 1.27.2), govulncheck v1.8.0.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only, and `git diff --stat v1.61.0..HEAD -- linalg/ mmap/` is empty. This release adds files to `audio/` and
> changes one function of the shared Whisper encoder's loader (a config-key alias and a tensor prefix); nothing else of consequence
> (the eight gpu backends' pins moved to v1.61.0 in the previous release's follow-up).

### Added — Voxtral's audio path in `audio` (goinfer S14.4b)

- `LoadVoxtralAudio` / `VoxtralAudio.Embed` / `EmbedWithTower`: Voxtral Mini's audio tower (the Whisper encoder), the four-frame stacking and the two-linear projector, float32 on the CPU; a clip's windows go in, the audio tokens' embeddings come out.
- `WhisperFeaturesWindows`: the front end of Voxtral's processor for clips of any length: padded UP to a multiple of 30 s, one log-mel over the whole signal (so the clamp's maximum and the reflect padding are the whole signal's), split into 3000-frame windows.
- `LoadWhisperEncoder` reads Voxtral's config spelling (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `intermediate_size` under `audio_config`) and the `audio_tower.` tensor prefix.
- Experimental tier; the `*ForTest` defect seams are test hooks, not a supported surface.

## [1.61.0] — 2026-10-08

`perfgate` VERDICT: not run — nothing it benchmarks changed (no file under `linalg/` or `mmap/` differs from v1.60.0)

STATEMENT: no reachable vulnerabilities in 16/16 modules at 54e2f1c (2026-10-09T03:18:53Z). nobara (linux/amd64), Go 1.27.2 (GOTOOLCHAIN=go1.27.2: the submodules carry no toolchain line, so a bare run scans them with the box's Go 1.27.0 and reports the stdlib advisories fixed in 1.27.2), govulncheck v1.8.0.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only, and `git diff --stat v1.60.0..HEAD -- linalg/ mmap/` is empty. This release adds files to `audio/` and
> changes nothing else of consequence (the eight gpu backends' pins moved to v1.60.0 in the previous release's follow-up).

### Added — speech front ends and encoders in `audio` (goinfer S14)

All float32, pure Go, no new dependency. Each one carries planted-defect seams (`*ForTest`) so a consumer's gate can prove
it goes red on a wrong implementation; those are test hooks, not a supported surface.

- **`WhisperFeatures(samples, mels)`:** the Whisper log-mel front end (transformers' `WhisperFeatureExtractor`, NumPy path,
  bit-exact on its goldens), for 80 and 128 mel bins; a mixed-radix 400-point FFT. `WhisperValidFrames(n)` is the frame
  count of `n` samples.
- **`QwenASRFeatures(samples)`:** Qwen3-ASR's variant of the same front end: variable length (no 30 s pad), a minimum
  length, the mel axis padded to a multiple of 100, and the validity mask (`QwenASRFeats`). It shares the log-mel core.
- **`LoadQwenASREncoder(dir)`, `QwenASREncoder.Forward` / `.Tower`, `QwenASRTokenCount(valid)`:** the AuT audio encoder
  (three stride-2 Conv2d, per-chunk sinusoid positions, 104-position attention windows) and its projector into the
  decoder's width; `QwenASRTokenCount` is the number of soft tokens `valid` frames produce.
- **`LoadWhisperEncoder(dir)`, `WhisperEncoder.Forward`:** the Whisper encoder (two Conv1d with GELU, learned positions,
  pre-LN layers, full 1500-position attention, final LayerNorm). The key projection has no bias, as in the checkpoint.

Gates live in goinfer (G-S14a, G-S14b, G-S14c, G-S14d), against transformers float32 references; aikit's own tests cover
the front end's FFT and edge cases and that each planted defect moves the output.

## [1.60.0] — 2026-10-08

`perfgate` VERDICT: not run — the package it benchmarks compiles to the same code as v1.59.0

STATEMENT: no reachable vulnerabilities in 16/16 modules at af5cf29 (2026-10-08T23:17:14Z). CI (ubuntu, linux/amd64), Go 1.27.2, govulncheck v1.8.0.

> **The toolchain moved to Go 1.27.2 in this release.** The Go 1.27.0 standard library carries advisories GO-2026-6607 to
> 6617 (net/http, its http2, net/textproto, crypto/tls), fixed in 1.27.2, which govulncheck v1.8.0 finds reachable from
> `benchmarks`. `go.mod` gains `toolchain go1.27.2` (CI's setup-go reads it; a consumer's build ignores it). golangci-lint
> moves from v2.13.0 to v2.14.0 everywhere it is pinned, because v2.13.0 cannot read Go 1.27.2's export data (version 5)
> and type-checked nothing; v2.14.0 reports 0 issues on the tree.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only. Since v1.59.0 no file under `linalg/` or `mmap/` changed (`git diff --stat v1.59.0..HEAD -- linalg/ mmap/`
> is empty). This release changes how `vision` loads the SigLIP tower, which is not on perfgate's path.

### Added — a SigLIP tower a device can build one block at a time

A device tower uploads its own copy of the weights, and goinfer's Metal one used to sit beside the host encoder's whole
float32 copy: on Gemma 3's so400m tower, 2.17 GB of blocks the host never ran, on a 16 GB Mac whose budget for the
decoder and the tower together is 4.2-4.9 GB (goinfer S18).

- **`LoadEncoderHead(dir, quant)`:** the encoder without its blocks (the config, the patch embed, the position table and
  the post-layernorm, a few MB). It is still a complete encoder: the CPU `Forward`, `Weights` and `GPUWeights` load the
  blocks at `quant` on their first call and keep them. `LoadEncoder` is now `LoadEncoderHead` plus that load, with no
  operation changed.
- **`Encoder.ForEachSiglipBlock(fn)`:** each block's float32 weights read from the checkpoint one at a time, for a
  device tower to upload and drop.
- **`Encoder.SiglipHead()`, `Encoder.Quantized()`, `Encoder.HasBlocks()`:** the head's weights, the precision the
  encoder was loaded at, and whether its blocks are on the host.

**Checked:** a head-only encoder's CPU `Forward` is bit-identical to `LoadEncoder`'s at both precisions, its streamed
blocks equal `Weights()`, and it loads no blocks until something needs them (`TestLoadEncoderHead_matchesLoadEncoder`).
In goinfer, the Metal tower built this way holds 1172 MB (f16) or 843 MB (its new int8 form) of the process's footprint
on Gemma 3, against 3.45 GB before, and the host's Go heap peaks at about 200 MB during the build.

## [1.59.0] — 2026-10-07

`perfgate` VERDICT: not run — the package it benchmarks compiles to the same code as v1.58.0

STATEMENT: no reachable vulnerabilities in 16/16 modules at e9f1310 (2026-10-07T23:18:20Z). `nobara-pc` (linux/amd64). e9f1310 is the commit before this line was added.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only. Since v1.58.0 no file under `linalg/` or `mmap/` changed (`git diff --stat v1.58.0..HEAD -- linalg/ mmap/`
> is empty), and `go list -deps -test ./linalg` names only those two. This release extends `vision` (float32 device-tower
> exports for SigLIP, Qwen3.5+/Qwen3-VL and GLM-OCR, and Qwen3-VL's DeepStack). None of that is on perfgate's path.

### Added — float32 device-tower exports for three more vision towers; Qwen3-VL DeepStack

A device tower (goinfer's Metal and CUDA towers) needs a tower's weights in the CPU tower's own layout, and the CPU tower's
host-side tail, so that its output can be compared with the CPU's and finished the same way. Gemma 4 had this since
v1.57.0. Added:

- **SigLIP (Gemma 3):** `Encoder.Weights()` returns `SiglipWeights` (float32, blocks as `SiglipBlock`), and
  `Encoder.FinishHidden(h)` applies the post-layernorm.
  - `Forward` is split into its patch embed, its blocks and that tail, with no operation changed.
  - The recomposition is bit-exact on the tiny tower with its norms randomised.
- **Qwen3.5+ and Qwen3-VL:** `Qwen3VisionEncoder.Weights()` (`Qwen3Weights`, `Qwen3Block`), `RopeTables`,
  `PositionEmbeds` and `FinishHidden` (the merger).
- **GLM-OCR:** `GlmOcrVisionEncoder.Weights()` (`GlmOcrWeights`, `GlmOcrBlock`), `RopeTables` and `FinishHidden`.
- **Shared by the two:** `VisionProj`, and `VisionSegments(gridTHW)` (each image's attention segments).
- **Qwen3-VL DeepStack.** A checkpoint declaring `deepstack_visual_indexes` loads instead of being refused.
  - The DeepStack mergers run their LayerNorm after the merge-unit shuffle, as transformers does.
  - **`Qwen3VisionEncoder.ForwardDeepstack`** returns each tapped block's merged rows beside the main ones. `Forward`
    is unchanged.
  - **`DeepstackFromHidden(k, h, gridTHW)`** is the host tail a device tower calls for set k.
  - The export covers a DeepStack tower: the tapped outputs, put through the tails, recompose `ForwardDeepstack` bit
    for bit.

**Checked:**
- **Tiny:** a Qwen3-VL tower with DeepStack (`testdata/qwen3vl-vision-tiny`, norms randomised) matches transformers
  exactly: the main rows and both DeepStack sets. With the post-shuffle norm dropped, the sets read 0.888 and 0.823.
- **Real:** in goinfer, Qwen3-VL-2B's tower matches transformers at every stage on four images, and its served image
  turns match.

### Fixed — `gpu/qwencuda`, `gpu/qwenmetal`: an allocation failure is an error, not a dead process

- **What went wrong:** `ForwardViT` grew its scratch unrecovered. So an image too large for the memory left beside a
  resident decoder panicked the serving process (goinfer S4: a 5,504-patch image on an 8 GB card).
- **A second fault:** the old buffers were released before the new ones were allocated. So the next forward after a
  failure died with "buffer is closed".
- **Now:** the new scratch is built first and installed only on success. On a failure the encoder retries once after
  releasing the old set, and otherwise is left cold, never dangling. `ForwardViT` returns the error.
- **Tested:** each backend has a test that forces a real failure and checks for an error, no leak, and a bit-identical
  forward afterwards. They ran on CUDA (nobara) and on Metal (an M1 Pro).
- These backends get their own tags, `gpu/qwencuda/v0.1.1` and `gpu/qwenmetal/v0.1.1`.

### Tests

- **`gpu`:** a Metal test of the fused W8A8 register kernels (`GEMMW8A8Bias`, `GEMMW8A8BiasAdd`) at SigLIP-so400m's
  shapes, ragged N = 4304 included. Before it, only their CUDA twins were tested.
  - It came from goinfer's S3: `visionmetal` disagreed with the CPU tower at real size.
  - That disagreement turned out to be int8 against int8. SigLIP's int8 tower is itself far from its float32 tower at
    real size (relative L2 0.16-0.52, the CPU tower and `visionmetal` alike). goinfer records it in
    `docs/measurements/siglip-int8-fidelity-2026-10-07.md`.

## [1.58.0] — 2026-10-06

`perfgate` VERDICT: not run — the package it benchmarks compiles to the same code as v1.57.0

STATEMENT: no reachable vulnerabilities in 16/16 modules at 07d3642 (2026-10-07T00:40:23Z). `nobara-pc` (linux/amd64). 07d3642 is the commit before this line was added.

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** perfgate benchmarks
> `./linalg` only. Since v1.57.0 no file under `linalg/` changed (`git diff --stat v1.57.0..HEAD -- linalg/` is empty), and
> nothing `linalg` or its tests import changed either: `go list -deps -test ./linalg` names only `linalg` and `mmap`, and
> `mmap/` is unchanged too. This release adds `audio`, extends `vision` (the Gemma 4 tower export and resize, the Qwen3.5
> mmproj loader) and adds a BF16 case to `embed`'s GGUF dequant. None of those is on perfgate's path; the two benchmark
> binaries it would build are the same code.


### Added — a Qwen3.5+ vision tower from a llama.cpp GGUF mmproj; a `TensorSource` seam; GGUF BF16

- **`vision.LoadQwen3VisionEncoderMMProj(path, quant)`** loads the Qwen3.5+ tower from a `clip` mmproj with projector
  type `qwen3vl_merger`: unsloth's mmproj files, or Ollama's `qwen3.5`/`qwen3.6` projector blobs.
  - The tensors map onto HF's by name, and the patch conv's two temporal halves are recombined.
  - The merger runs HF's erf GELU, not llama.cpp's tanh.
  - It refuses another projector type, DeepStack, an epsilon the tower does not run, and an unsplit patch conv.
- **`vision.ReadQwen3MMProjConfig(path)`** reads the config with the same refusals and no weights.
- **The seam:** `vision.TensorSource` and `LoadQwen3VisionEncoderFrom(cfg, src, quant)`. `LoadQwen3VisionEncoder`
  (safetensors) now goes through it too; its tiny parity is unchanged at 1.000000000.
- **`embed`'s GGUF reader reads BF16 tensors** (ggml type 30), which Ollama's projector blobs use.

**Checked** in goinfer on Qwen3.5-0.8B:
- the F32 and BF16 mmproj files and Ollama's blob give the safetensors tower's features bit for bit (F16 within 7e-5);
- Ollama's 9B projector matches the 9B checkpoint bit for bit.

### Changed — `vision.Gemma4Preprocess` resizes like the reference processor: torchvision's antialiased bicubic, bit for bit

`Gemma4Preprocess` now resizes with **`ResizeBicubicAA`** (new, exported): torchvision's antialiased bicubic on the uint8
image, as `Gemma4ImageProcessor` does (`resample=3`). The resize is skipped when the image is already at its target size.
It used to be bilinear. `Gemma4PreprocessResize(data, budget, Gemma4Bilinear)` keeps the old resampler.

**Checked:**
- `TestResizeBicubicAA_matchesTorchvision` equals torchvision 0.29.1 on 12 seeded cases, every value (golden and pin
  script in `testdata/bicubic-resize/`, `scripts/oracle/pin_bicubic_resize.py`). Three planted defects turn it red.
- In goinfer, transformers' `Gemma4ImageProcessor` gives the same pixels (SHA-256 equal) on four real images.
- EmbeddingGemma 2's image embeddings read 1.000000000 against sentence-transformers through it.

The [0, 1] rescale is the processor's to the bit: a multiply by `float32(0.00392156862745098)`, as torch does it.
Dividing by 255 differs from it by one ulp on 126 of the 256 byte values, which on one real Gemma 4 prompt was enough to
change the greedy reply. The resize was moved here from goinfer's `embeddinggemma2`, so Gemma 4 and EmbeddingGemma 2 share one copy. Also
corrected: `vision/preprocess.go`'s note said Gemma 3's processor is bicubic; its config says bilinear (`resample: 2`).

### Added — `audio`: Gemma 4's audio tower (gemma4_audio) and its log-mel front end, in pure Go

New package `audio`.
- `Gemma4Features` turns 16 kHz mono samples into the extractor's log-mel ([T, 128] over the valid frames):
  - periodic Hann, applied in f32;
  - a 512-point rFFT magnitude;
  - an HTK mel bank with no norm;
  - `ln(mel + 0.001)`;
  - truncation at 30 s.
- `LoadGemma4AudioEncoder` and `Forward` are the conformer tower and its `embed_audio` projection to the text width:
  - the conv subsampler;
  - 12 blocks with chunked local attention (a 12-key causal window, relative-position keys, `per_dim_scale` through
    softplus, a softcap of 50);
  - a GLU and a causal depthwise conv;
  - every `ClippableLinear` clamp.
- `ForwardStages` exposes the subsampler, each block and the tower for per-stage differencing. `Subsample` and
  `FinishBlocks` split the tower for a device-resident port.

The tower is shared by EmbeddingGemma 2 and Gemma 4 E2B/E4B.

**Checked** in goinfer against transformers 5.19.0 (sdpa; eager inverts the audio mask):
- Real EmbeddingGemma 2 checkpoint, three clips (0.37, 2.37 and 7.83 s):
  - the log-mel within 4.8e-7;
  - every stage at cosine 1.000000;
  - the end-to-end embeddings at 1.000000000.
- A committed tiny random tower with finite clip bounds: every stage at 1.000000000.
- Planted defects each turn the gate red: the window one wider, the transposed flatten, the clamps skipped, no
  softplus, a centred conv.

### Added — the Gemma 4 vision tower's weights, exported for a device-resident tower (goinfer EmbeddingGemma 2, Phase VM)

`vision.Gemma4Encoder.Weights()` returns the tower up to its pool in float32: the patch embed, both position tables,
and per layer the four norms, the q/k norm weights and every projection with its `Gemma4ClippableLinear` bounds
(`Gemma4Proj`, ±Inf when unclipped). `vision.Gemma4RopeTables` is the axial 2-D RoPE, and
`Gemma4Encoder.FinishHidden` runs `Forward`'s tail (the pool, the √hidden scale, standardize, the unscaled norm and the
projection) from the last layer's output, so a GPU tower and the CPU share one tail. A quantized load is refused by
`Weights`. `Forward` is unchanged (the tail moved into a helper both call): the tiny golden still reads cosine
1.000000000. `TestGemma4Weights_reproduceForward` builds a tower from the export alone and matches `Forward` at
1.000000000 with the fixture's clip bounds on and random position tables (the fixture's own are all ones, which hid a
swapped table); a dropped clamp, an unnormalised v, swapped tables and the wrong RoPE theta each turn it red.

### Tests — the Qwen3.5 vision tower's tiny checkpoint is committed, so its parity test runs on a clean checkout (found by the 2026-10-06 queue review)

`testdata/qwen35vl-vision-tiny` (584 KB) was untracked and its `*.safetensors` weights gitignored, while its golden (`testdata/qwen35vl_vision_golden.json`) was committed. On a clean checkout, CI included, `TestQwen3VisionEncoder_parity` (`vision/`; the checkpoint's only parity test) therefore skipped and counted as green (checked at the parent commit: it SKIPs there and PASSes here, in a fresh worktree each; the other two Qwen3 vision tests do not use the tiny checkpoint): the same hole the two other tiny vision checkpoints had until 2026-10-05. The checkpoint is now tracked (a `!` rule after `*.safetensors`, like `siglip-tiny` and `qwen25vl-vision-tiny`); the committed pair passes locally and in a fresh worktree (see the commit). No library code changed.

## [1.57.0] — 2026-10-05

`perfgate` VERDICT: PASS — no regression vs v1.56.1 above each shape's floor — 8/47 shapes resolve the 5.0% class

> **Read this verdict for what it is: no shape regressed above its floor, and most shapes cannot see 5%.** The default run (6 visits, 200 ms) on `nobara-pc` found 39 of 47 shapes BLIND to the 5% class (floors of 7% to 26% on a box whose floors are usually tighter; load was settling from the test suite when it started). Every W4A8 entry was restructured in this release (quantize into scratch, then the shared dispatch), so a second run was aimed at the entry-level benchmarks alone, 10 visits at 400 ms and a settled box: `BenchmarkMatmulBTW4A8Canonical`, `BenchmarkMatmulBTW4A8SplitHalfTile` and `BenchmarkW4A8_allocVsInto`, VERDICT: PASS, 3/12 shapes resolve the 5.0% class (`SplitHalfTile` M32 +0.62% at a ±4.0% floor and M128 -0.12% at ±3.2%, `Canonical` M128 -0.74% at ±4.8%). The nine shapes it is blind to moved by -4.58% to +1.92% (`allocVsInto/Into`, the quantizing entry itself, +1.92% at a ±8.2% floor), so on those a green is only evidence against a larger regression. Bit identity, not speed, is what this release proves: the Pre entries are the same dispatch the quantizing entries run.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 69822b0 +dirty (2026-10-05T23:25:01Z). `nobara-pc` (linux/amd64). The `+dirty` is an untracked `testdata/qwen35vl-vision-tiny/` that is not part of this release.

### Added — W4A8 on an activation quantized once (goinfer audit R-13); the grouped batch quantizes once (R-14)

A caller that runs several W4A8 projections over one input (q, k and v of one normed row; gate and up; every routed expert of a MoE layer) re-quantized the same activation in every call. Quantization is deterministic, so the
repeats were dead work.
- **New:** `ActQ`, `QuantizeActQ` and `WeightMat.QuantizeActW4A8` quantize once (one scale per row, or per group, as the matching entry would), and `WeightMat.MatmulBTW4A8PreInto` and `MatmulBTW4A8F16Pre` run the W4A8 kernels on
  it. A block quantized for the wrong M, K or activation group is refused, not run.
- **Bit-identical by construction:** every quantizing W4A8 entry (`WeightMat.MatmulBTW4A8Into` on each arch, `MatmulBTW4A8F16Into`, the grouped dispatch and its fast-rows, canonical and reference kernels, the arm64 row4
  decode and tile paths, the amd64 split-half paths) is now "quantize into scratch, then the shared dispatch", and the Pre entries are that dispatch. The internal quantizing wrappers that only fed it are removed.
- **`MatmulBTW4A8Batch` with an activation group** quantized `a` once per op; it now quantizes once for the batch (into the workspace's own `batchQ`, apart from the kernels' scratch). Its single fork/join across ops, and the
  grouped fast rows' per-row scale widening at M > 1, are not changed here.
- **Gates:** `TestW4A8Pre_bitIdenticalToQuantizingEntry` (canonical and repacked layouts, M = 1-5, groups 0, 32 and 64, one block feeding two weights, and the free function), `TestW4A8Pre_refusesAMismatchedBlock`,
  `TestW4A8Batch_groupedQuantizesOnceBitIdentical`. A mutation that quantizes per row whatever the group fails the first; one that hands every row row 0's scales in the shared fast-rows path fails the existing
  `TestActGroup_row4MultiRow` (the shared path's own tests carry it, since both entries run it). `linalg` passes on arm64 (default, `aikit_nodotprod`, `aikit_checks`) and on amd64 under Rosetta, which has no AVX2: the
  split-half kernels skip there and want an AVX2 box.

### Tests — the two tiny vision checkpoints are committed, so their parity tests run on a clean checkout (found by the gpu gate, 2026-10-05)

`testdata/siglip-tiny` (134 KB) and `testdata/qwen25vl-vision-tiny` (791 KB) were gitignored and regenerated per machine, while their goldens (`siglip_vision_golden.json`, `qwen25vl_vision_golden.json`) were committed. On any clean
checkout, CI included, `TestSiglipEncoder_parity` and `TestQwenVisionEncoder_parity` (`vision/`) and every test of `gpu/qwencuda` and `gpu/visioncuda` printed a skip and counted as green: `gpudevice` run from a clean worktree reported those two
modules `SKIPPED (0 passed)`. The checkpoints are now tracked (a `!` rule per file after `*.safetensors`, like `glm-ocr-vision-tiny`), since each golden is valid only against its exact weights and regenerating rewrites both. Verified
against the committed pair in a fresh worktree: the two `vision/` tests pass on amd64 and on arm64 under QEMU (`-cpu max` and `-cpu cortex-a72`), and `gpu/qwencuda` and `gpu/visioncuda` run 3 and 4 tests on the CUDA box. No library code
changed. The `*cuda` modules still skip on CI runners, which have no GPU; the `vision/` tests are what CI newly exercises.

### Tests — the output contracts, run on Apple silicon, plus the encmetal device path (goinfer audit R-11)

No code changed. v1.56.1's poison probes were verified on amd64 and under QEMU; this records the native run and closes the device-path gap.

- **Native arm64** (Apple M1 Pro, macOS 26.6.2, Go 1.27.0, at `1a12562`): `TestOutputContract_*` passes in `linalg` with 245 cases in the default build (241 poison subtests, including all eight arm64-only row4 cases) and 234 with
  `-tags aikit_nodotprod` (only the repack cases register there), and 245 with `-tags aikit_checks`; 0 fail, 0 skip in each. `embed` and `encoder` pass. **No arm64 kernel reads or accumulates into `dst`, or leaves part of its
  covered region unwritten.** The full suite: 18 packages ok, 0 FAIL, 61 skips (21 need `AIKIT_HARNESS`, about 34 are missing local models, the rest opt-in env gates), none for lack of DotProd.
- **`TestEncMetal_outputContract`** (`gpu/encmetal/outputcontract_test.go`, darwin) proves `MatmulBT` and `MatmulBTQ8` "overwrite `dst[:M*N]`; do not pre-zero" on the DEVICE path, on an aligned (`gemm_f32_sg_big`) and an
  unaligned (`gemm_f32_sg`) shape, each over twice `minGPUFlops`: NaN-filled `dst`, finite result, guard tail untouched bit for bit, and byte-identical to a 7.5 pre-fill. The device path is asserted rather than inferred (the backend's
  output buffer grows to `M*N`, and the result differs bitwise from the CPU backend's). **Shown red:** skipping the last element of the copy-back (`backend.go` `gpuMatmul` and `gpuMatmulQ8`) fails the matching cases.
- **Gates on the same tree (macbookpro.lan):** `gpudevice` PASS 6/6 applicable modules, `gpugate` PASS 5/6 (`ptx-repro` n/a on darwin). Both need `GOWORK=off` on a machine whose `GOWORK` points at a workspace that does
  not include `tools/`.
- **`TestEncCUDA_outputContract`** (`gpu/enccuda/outputcontract_test.go`, linux) is the same test on CUDA, run on an RTX 2070 SUPER. It covers BOTH readback paths, not one: the pinned-staging path (operands at or under
  `pinnedStageMaxBytes`: `UploadAsync`, `ReadToHost`, a host copy into `dst`) on an unaligned shape, and the blocking path (`gpu.Download` straight into `dst`) on an aligned and an unaligned one, for `MatmulBT` and
  `MatmulBTQ8`. **Shown red on all four readback lines:** skipping the last element of the pinned copy and of the blocking download, in `gpuMatmul` and in the Q8 path, each fails exactly the matching cases.

## [1.56.1] — 2026-10-05

`perfgate` VERDICT: not run — every Go file changed since v1.56.0 compiles to the same code: only comments differ

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** Since v1.56.0 the library's non-test Go files changed in 40 places (the output-contract doc lines, the corrected
> `QuantizeGroupInt4Row`, `AttendTileFused` and `gpu.NewBufferLen*` docs) and by nothing else; the rest is new tests, one manual CI workflow (`dotprod-ab`) and the gpu backends' go.mod pins. Checked mechanically, not argued:
> each of the 40 files was parsed at `v1.56.0` and at this tree with comments dropped and reprinted, keeping every `//go:` and `// +build` directive, and all 40 are identical. The checker is shown able to fail: run
> against `linalg/dotprod_arm64_other.go` at `v1.54.0` (whose build tag changed in v1.56.0) it reports `CODE DIFFERS`. perfgate on `nobara-pc` (linux/amd64) would build two identical binaries; a verdict from it would be
> noise.

STATEMENT: no reachable vulnerabilities in 16/16 modules at e636c78 +dirty (2026-10-05T16:25:51Z). `nobara-pc` (linux/amd64). The `+dirty` is this release's own uncommitted prep plus an untracked `testdata/qwen35vl-vision-tiny/` that is not part of it.

### Documentation + tests — every exported writer states its output contract (goinfer audit R-11)

No kernel changed. Before this, a caller could not tell from a doc comment whether a kernel wanted its `dst` zeroed first, and goinfer carried `clear(dst)` calls ahead of
kernels that overwrite every element they cover (dead work), plus a Metal-only reliance on `NewBufferLen` being zero-filled.

- **One `Output contract:` line per exported writer** in `linalg` (about 80 functions, every arch variant included), `embed` (`DequantMXFP4Blocks`, `DequantMXFP4Split`,
  `L2Normalize`, `GGUFFile.RowDequantizer`'s closure), `encoder` (`Backend.MatmulBT`, `Q8Backend.MatmulBTQ8` and the CPU, CUDA and Metal implementations), and `gpu`
  (`Download`, `ReadToHost`, `CopyDevice`). Each is one of `overwrites <out>; do not pre-zero`, `zeroes <out> internally`, `accumulates into <out>; caller zeroes`, or
  `rewrites <out> in place`. The finding: **no aikit CPU kernel accumulates into its output.** `MatmulBT`, `MatmulBTInto`, `MatmulBTQ8Fused*` and `PackSignBits*` clear their span
  themselves; everything else writes every element it covers.
- **Two docs that were wrong or silent.** `QuantizeGroupInt4Row` said "packed is assumed zeroed on entry"; only the pad nibble (the high nibble of the last byte when `cols` is odd) is
  never written, so only that needs zeroing, and only for odd `cols`. `AttendTileFused` now says its `mm` callback must overwrite `dst` (it is handed scratch holding the previous key
  block's scores), and that `linalg.MatmulBT` qualifies.
- **`gpu.NewBufferLen`, `NewBufferBytes` and `NewBufferLenOf`: behaviour unchanged, docs corrected.** CUDA's are uninitialized (`cuMemAlloc`); Metal's are zero-filled
  (`newBufferWithLength`), and the Metal docs wrongly said "uninitialized". Both now say what they return and that code shared across backends must not rely on zeros.
- **Poison tests make the contracts gates.** `linalg/outputcontract_test.go` runs every portable writer with its output filled three ways (`0xFF`, which is NaN as a float; zeros;
  a finite pattern) and requires no NaN in the covered region, byte-identical results across the three fills, and untouched guard bytes past the region; scratch buffers (the f64
  accumulators, `FusedAttnScratch`) are poisoned too, and the results may not depend on them. 227 cases on amd64. A meta-test proves the gate fails on a planted bug, and two
  real-kernel mutations (dropping `MatmulBT`'s clear, skipping `ExpF32Into`'s last element) each turn it red. Companions: `embed` (every ggml dequantizer plus the two MXFP4 entry
  points), `encoder` (the CPU `Backend.MatmulBT`), `gpu` (pins the NewBufferLen* docs against both backends' source).
- **`TestOutputContract_everyWriterIsDocumented` keeps it that way**: it parses the source (so the arm64 and amd64-only files count on any host), requires a recognised contract line on
  every exported function with a `dst` or `sums` parameter plus a listed set whose outputs are named otherwise, and fails on a stale list entry. Its first run found three writers
  the author's own survey had missed (`Q8Backend.MatmulBTQ8` and its two device implementations).
- **Where it ran.** amd64 default and `aikit_noavx512` / `aikit_noavx2` / `aikit_nopopcnt`; the generic kernels via `GOARCH=riscv64` under qemu-user (a 32-bit `GOARCH=386` build cannot
  compile the package's existing tests, which use 1<<62 constants); arm64 under qemu-aarch64 with `-cpu cortex-a72` (no DotProd: only the plain-Go repack helpers run) and `-cpu max`
  (DotProd: the row4 matmul, tile, prefetch and deshared kernels run too). **Not run: native arm64 hardware** (QEMU is an emulator; the row4 assembly wants a real-core pass).
  Run `go test ./...` in `aikit` on an Apple-silicon Mac.
- **The `gpu/` doc and test changes are in the root tag's tree but not in a `gpu/vX.Y.Z` release.** The gpu module versions separately and its tag ritual needs a Mac and an NVIDIA box; no gpu code changed in this release's diff. The first `gpu/` tags to follow (v0.33.4, v0.33.5) carry them, together with the earlier Encoder bind-limit change described at the end of this section.

### Documentation — "the base kernels" on a core without DotProd are SMULL/SADALP for int8 only; int4 W4A8 runs scalar Go

The v1.54.0, v1.55.0 and v1.56.0 notes, the `aikit_nodotprod` tag's comments and the `qemu-nodotprod` job describe the code a core without DotProd runs as "the base SMULL/SADALP kernels". That is true of the int8 dot
(`dotI8NEON`). It is **not true of int4 W4A8**: `dotW4A8` has an SDOT kernel and no non-DotProd one, so without DotProd it falls back to the pure-Go scalar reference `dotW4A8Scalar`, which `TestDotProdVsBase_AB`
measured at about 28x slower than the SDOT/row4 path for decode and about 36x for prefill on a Cobalt 100 (a pre-registered kernel-level A/B, run on both ubuntu-24.04-arm and windows-11-arm with the same result; int8 is about 1.5x and 4x; the whole-token effect is smaller and unmeasured; goinfer `docs/measurements/dotprod-windows-arm-2026-10-04.md`). Windows on ARM ran that scalar path for every int4 matmul before v1.56.0. Nothing in the code changed for this.

### Added — an on-demand DotProd-versus-base A/B (`dotprod-ab`, `linalg/dotprod_ab_arm64_test.go`)

`TestDotProdVsBase_AB` times the SDOT kernels and the row4 int4 layout against the base SMULL/SADALP kernels in ONE process (it flips `hasDotProd` between arms, which alternate which goes first each round), on the
Qwen2.5 0.5B / 1.5B / 7B decode and prefill projections, for int4 and int8, graded by a pre-registered rule (`dotprod_ab_stats_test.go`, unit-tested at its boundaries). It runs only with `AIKIT_DOTPROD_AB=1` and
skips on a core without DotProd; the `dotprod-ab` workflow (manual) runs it on `ubuntu-24.04-arm` and `windows-11-arm` (both Azure Cobalt 100). A guard checks that both arms compute the same result before timing
(shown red by planting a different weight). Kernel-level: direction, not a served speed.

### Fixed — `gpu.Encoder` checks how many buffers a dispatch binds, and holds Metal's full 31

`Encoder.Dispatch`, `Dispatch2D` and `DispatchTG` bound their buffers through a fixed `[16]` scratch with no length
check. A 17th buffer was not a memory overrun: Go's bounds check caught it and panicked with `index out of range [16]
with length 16`, which names neither the limit nor what to do. goinfer's widest dispatch already binds 15
(goinfer's Metal audit, finding C-N01), so one more binding would have hit it.

- **The three copy loops are now one helper**, `Encoder.bindBuffers`, which does the fill and the single
  `setBuffers:offsets:withRange:` send. It allocates nothing; the message is built only on the panic path.
- **The scratch holds Metal's limit**, 31 (`maxBindBuffers`): the "Maximum number of entries in the buffer argument
  table, per graphics or kernel function" row of Apple's Metal feature set tables, which reads 31 for every GPU family
  from Apple2 through Apple10 (edition of May 21, 2026).
- **A 32nd buffer panics with a message** that gives the count and the limit and says the kernel must bind fewer
  buffers. `Pipeline` carries no name, so the stack trace identifies the call site.
- **Test:** `TestEncoderBindBuffers_limit` (darwin, real device) runs a kernel binding exactly 31 buffers through all
  three entry points and checks an index-weighted sum, the last buffer included, then checks the panic message for one
  more. **Run on a real Metal device (a Mac) on 2026-10-02: 6 of 6 pass with no skips, and with the guard removed the
  three over-limit cases fail with Go's `index out of range [31] with length 31` while the three at-the-limit cases
  still pass.** Metal compiled and correctly ran a kernel with 31 `[[buffer(n)]]` arguments plus a `[[threadgroup(0)]]`
  argument through `DispatchTG`.

No API change.

**Where it shipped, corrected 2026-10-05.** This entry sat under Unreleased long after the code was released, and its "rides the next release" was true only for the `gpu/` module. The change (`a143d8d`, 2026-10-02) has been in the root tree since v1.53.0, but the last `gpu/` tag before it was `gpu/v0.33.3`, so **`gpu/v0.33.4` and `gpu/v0.33.5` are the first `gpu/` tags that carry it**. Both tags' messages say "no code or API change", which is wrong: they carry this one code change (`Encoder.bindBuffers`, the 31-buffer limit and its panic message) on top of the documentation and test changes. Tags are immutable, so this note is the correction. A consumer pinned to `gpu v0.33.3` or earlier, as goinfer's `metal/` and `cuda/` modules were, still has the unchecked `[16]` scratch.

## [1.56.0] — 2026-10-04

`perfgate` VERDICT: not run — the compiled library is byte-for-byte the v1.55.0 code on every platform the benchmarks run on

> **PERFGATE EXCEPTION: perfgate was not run for this release, because it would compare identical code.** Since v1.55.0 the library gained one file, `linalg/dotprod_arm64_windows.go` (and its test), and one build tag
> changed (`dotprod_arm64_other.go` now also excludes windows); everything else is CI configuration, `tools/qemunodotprod`, the CHANGELOG and the gpu backends' go.mod pins. Checked mechanically, not argued: `go list`
> of `./linalg` for `GOOS/GOARCH` linux/amd64 (90 files), linux/arm64 (95), darwin/arm64 (95) and windows/amd64 (90) returns the SAME compiled file set (Go and assembly) on v1.55.0 and on this tree; only windows/arm64
> differs, by exactly one file swapped (`dotprod_arm64_other.go` for `dotprod_arm64_windows.go`). perfgate runs on `nobara-pc` (linux/amd64), where it would build two identical binaries; a verdict from it would be noise
> (v1.55.0's own run showed three shapes moving by 6-8% on a release that changed no kernel) and would say nothing about Windows ARM, which no perfgate box covers. The windows/arm64 change is the probe itself, whose
> speed effect (the SDOT kernels instead of the base ones on cores that have DotProd) is **unmeasured**.

STATEMENT: no reachable vulnerabilities in 16/16 modules at b7f42fc +dirty (2026-10-05T01:13:56Z). `nobara-pc` (linux/amd64). The `+dirty` is an untracked `testdata/qwen35vl-vision-tiny/` that is not part of this release.

### Added — DotProd is detected on Windows on ARM

`detectDotProd` returned `false` on every arm64 OS but Linux and Darwin, so a Windows ARM machine whose CPU has DotProd (Snapdragon X, Azure Cobalt 100) ran the base SMULL/SADALP kernels and the canonical int4
layout. `dotprod_arm64_windows.go` now asks Windows, `IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)` from kernel32, with no new dependency; an older Windows that does not know the feature returns
false, the safe direction. Other arm64 OSes (FreeBSD, ...) keep the conservative `false`. `ActiveKernels()` and goinfer's `check --hardware` therefore show `dotprod` there. **Tested only on the CI runner**
(`windows-arm64`, `windows-11-arm`, Cobalt 100): the probe's test fails unless Windows reports DotProd when `AIKIT_EXPECT_DOTPROD=yes`, and the whole suite runs on the SDOT kernels for the first time on Windows. Cross-built clean
for linux, darwin, freebsd and windows on arm64 and for windows and linux on amd64; the assembly uses no x18 (Windows' platform register; one comment mentions it). It cannot be run off a Windows ARM machine.

### Added — CI runs the `linalg` suite on a CPU without DotProd (`tools/qemunodotprod`)

The `aikit_nodotprod` step forces the base arm64 kernels on a runner that has DotProd, so a test or kernel that calls an SDOT instruction without asking `hasDotProd` still passes there and dies with
SIGILL on a real Cortex-A72 (a Raspberry Pi 4). One such test, `TestActGroup_row4KernelMatchesReference`, was found by running the suite under QEMU by hand on 2026-10-04 and guarded in v1.54.0.
`go run -C tools ./qemunodotprod` is that run as a CI job (`qemu-nodotprod`, ubuntu-latest): it cross-compiles the arm64 test binary and runs every test in its own `qemu-aarch64-static -cpu cortex-a72` process,
so a SIGILL names its test. It fails unless the kernel-report test says arm64 with DotProd neither detected nor active (a green run on the wrong CPU is the failure it is built to refuse), skips the FMA-peak
timing probe by name (it infers the clock from throughput and read 0.35 GHz emulated), and prints the denominator: on 2026-10-04, 216 tests in 1 min 25 s on 4 jobs, 156 ok, 60 skipped by the tests themselves,
none SIGILL, timed out or failed. **Shown red:** a throwaway test calling `dotI8SDOT` with no guard fails the run as `SIGILL`, named. No library code changed.

## [1.55.0] — 2026-10-04

`perfgate` VERDICT: FAIL — 3 regression(s) vs v1.54.0 across 47 shapes, confirmed on a second measurement

`perfgate` VERDICT: PASS — no regression vs v1.53.0 above each shape's floor — 11/47 shapes resolve the 5.0% class

> **PERFGATE EXCEPTION: the FAIL against v1.54.0 is not a regression in this release.** The three shapes are `BenchmarkAttendTileFused_expKind/np576|np1024|np2048/contract` (+6.5%, +7.5%, +8.5%, floors
> +-5.5%, +-2.6%, +-2.3%), and they reproduced on the second measurement. The same tree against **v1.53.0 is flat on all four `contract` shapes** (-0.19%, -0.16%, +1.58% and -0.24%, np196 to np2048, inside floors of
> +-2.4%, +-9.8%, +-2.0% and +-4.5%): 1.55.0 runs this kernel at the v1.53.0 speed. And the v1.54.0 release's own gate measured the same shapes about 7% FASTER than v1.53.0 (-6.9% at np1024, -6.8% at np2048,
> `scoped, not published`), so v1.54.0 is the outlier, not this tree. This release changes no kernel and none of the code the benchmark runs: it adds `selfcheck.go`, three small per-arch files and one new
> exported function pair (`SelfCheck`, `ActiveKernels`), and the benchmark exercises the AVX2 exp-contract asm. A speed that moves by +-7% in both directions across releases that add only unrelated code is what
> a code-alignment sensitivity looks like; that is consistent with the evidence above and is NOT demonstrated here (no alignment experiment was run). The other FAIL candidate the first pass raised
> (`BenchmarkQuantizeRowInt8/scalar/K8960`, +27.9% with a floor of +-23.8%) did not reproduce. Run on `nobara-pc` (linux/amd64, Ryzen 7 3700X) at a 1-minute load of 0.7 before each run.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 71d1c2c +dirty (2026-10-04T15:32:46Z). `nobara-pc` (linux/amd64). The `+dirty` is the CHANGELOG edit and the new files, which are staged.

### Added — `linalg.SelfCheck(repair)` runs the dispatched CPU kernels against their references, and `linalg.ActiveKernels()` reports the tiers in use

A dispatcher picks its kernel from a flag detected once at init, so a machine nobody here owns can select a kernel that has never run, and a wrong kernel returns slightly wrong numbers instead of crashing
(the 2026-09-24 AVX-512 VNNI accumulator bug moved a logit by 3.2e-3 and surfaced only because one CI runner had the CPU). `SelfCheck` runs the DISPATCHED `dotI8`, `dotW4A8` and `QuantizeRowInt8` against the
portable scalar references on small fixed seeded inputs, held to **the agreement aikit's own tests already assert for each** (exact for `dotI8` and the quantizer, a relative 1e-5 for `dotW4A8`), plus the
centering check that pins the 2026-09-24 fix (an exact float64 reference and the recursive-summation bound). It invents no tolerance, and takes about 1 ms (1.19 ms cold, on a Ryzen 7 3700X).
With `repair` a mismatch turns the highest active tier off (AVX-512 VNNI, then AVX2 on amd64; DotProd on arm64; the derived flags with it) and checks again, so a bad tier degrades to the next instead of producing
wrong numbers; call it before concurrent use, because the flags are plain package variables. `SelfCheckReport` carries the first pass's mismatches (kernel, observed, allowed, detail), the tiers disabled, and what
remains. `ActiveKernels()` reports the ISA tiers detected (read fresh) against those active, and `ForcedFallbacks()`, for a hardware report.
**Shown able to fail:** a model of the PRE-FIX 2026-09-24 kernel (two f32 accumulators combined at the end) misses the centering bound by 10.4x and is declined, and the fixed arithmetic is accepted; a real
off-by-one planted in the AVX2 `dotI8` path is caught through the production dispatch and named (`n=65`), and passes once AVX2 is forced off; a repair test steps a kernel that is wrong only while AVX2 is on
down to the next tier. Run on amd64 normally and under each forced tag, and on arm64 under QEMU on a DotProd core, a core without it (`-cpu cortex-a72`) and under `aikit_nodotprod`. The AVX-512 VNNI repair
test skips here (no AVX-512); it is for a VNNI host or Intel SDE. This is goinfer's hardware-coverage task H2 (CPU-ISA part) and H3's kernel report.

## [1.54.0] — 2026-10-04

`perfgate` VERDICT: PASS — no regression vs v1.53.0 above each shape's floor — 7/47 shapes resolve the 5.0% class

Read that green as "no regression above each shape's floor", not "no regression": the sensitivity line was `7/47 shapes have a floor <= 5.0%`, and 40 shapes are BLIND to the 5% class (floors mostly +-5% to
+-30%: `nobara-pc` was not as quiet as perfgate wants, its 1-minute load average was 5.3 when it started because the preflight had just finished). The release adds no kernel code (one package variable, one
exported function, and files compiled only under the new `aikit_no*` tags), so none of the timed paths changed; the PASS is consistent with that and is not what establishes it.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 1c07223 +dirty (2026-10-04T13:57:27Z). `nobara-pc` (linux/amd64). The `+dirty` is this CHANGELOG edit alone.

### Added — `aikit_noavx512`, `aikit_noavx2`, `aikit_nopopcnt` and `aikit_nodotprod` force the narrower CPU kernels, and `linalg.ForcedFallbacks()` reports which

A dispatcher picks its kernel from a flag detected once at init (`hasAVX2`, `hasAVX512VNNI`, `hasDotProd`, ...), so on a machine that has the feature the portable and narrower-ISA paths never run
in CI. Building with one of these tags makes the flag read false (the derived flags, `hasQ4KAVX2` and `hasAVX512VNNIVL`, are set explicitly, because they were computed at variable-initialisation time),
so the same suites execute the fallback on any runner. The tags only ever turn a fast path off, and are for CI and tests, not production. **`ForcedFallbacks()` returns the tags in effect** (nil in a normal
build), and `TestForcedFallbacks_expected` fails when `AIKIT_EXPECT_FORCED` names a different set, so a `-tags` value that matched no file cannot pass silently. CI runs `linalg` under each tag on amd64
(`forced-fallbacks`) and under `aikit_nodotprod` on the native arm64 runner. Measured on a Ryzen 7 3700X (no AVX-512): the suite under `aikit_noavx2` is 727 passed and 40 skipped (the base is 800 and 12) and
takes 25 s against 17 s; with a fallback made to panic, the base run stays green and the tagged run fails. `aikit_noavx512` equals the base on a CPU without AVX-512, as it must. The arm64 leg's first CI run found four tests that assumed DotProd and failed under `aikit_nodotprod`, and running the whole arm64 suite under QEMU (`-cpu cortex-a72`, a core with no DotProd) found a fifth that
crashes with SIGILL by calling the row4 SDOT kernel directly: all five now skip without DotProd (they would have failed on real Cortex-A72 hardware too). Under emulation 211 of 212 arm64 tests pass in the forced build; the
one that does not, `TestFMAPeak_empirical`, is a throughput measurement that does not finish under emulation.
This is goinfer's hardware-coverage task H1.3 (`docs/tasks/task-hardware-coverage-2026-10.md`).

## [1.53.0] — 2026-10-03

> **PERFGATE EXCEPTION: no perfgate run for this release.** perfgate times `linalg` kernels only, and this release
> changes no `linalg` file and no `go.mod` / `go.sum` (checked against `v1.52.0`). Its one production change is in
> `embed`: a new file (`embed/gguf_split.go`), plus a per-tensor data-section field that `tensorBytes` and
> `RowDequantizer` read through (nil, and so the old `g.data`, for every single-file GGUF). perfgate would time the
> same binary twice.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 7188f06 (2026-10-03T16:44:11Z). `nobara-pc` (linux/amd64).

### Added — `embed.OpenGGUFSplitMmap` opens a llama.cpp split GGUF as one file

llama-gguf-split writes a big model as `<name>-00001-of-0000N.gguf` …, each shard a complete GGUF holding some of the
tensors, with `split.no`, `split.count` and (on the first) `split.tensors.count` in its metadata. Uploaders split
mainly to get a quant under HuggingFace's 50 GB per-file limit. `OpenGGUFSplitMmap(paths)` maps every shard, takes
the first shard's metadata as the model's, and unions the tensor directories. `Tensor`, `RowDequantizer` and `Q4KRaw`
then read each tensor from whichever shard holds it, exactly as from a single file. For goinfer's split-GGUF pull and
load, see goinfer's task-checkpoint-fetch-2026-09.md, P4.

- **A bad set is refused at open**, before any weight is read: a shard whose `split.no` or `split.count` does not
  match its place in `paths` (a missing or misordered shard), a tensor named by two shards, or a union short of the
  first shard's `split.tensors.count`. One path is `OpenGGUFMmap`.
- **Close unmaps every shard**, and a tensor read afterwards is an error, as for a single file, rather than a read
  of an unmapped page.
- **How it works:** each tensor's directory entry now records the data section its offset is relative to (nil for a
  single file's own). Single-file behaviour is unchanged.
- **Tests (`embed/gguf_split_test.go`):**
  - A five-tensor F32 model is written as one file and as three shards laid out the way llama-gguf-split lays them
    out. Every tensor reads bit-identically through `Tensor` and `RowDequantizer`.
  - Four bad sets are refused, each with its own message, and a read after Close errors.
  - Dropping the per-tensor section fails the identity test.

## [1.52.0] — 2026-10-02

> **PERFGATE EXCEPTION: no perfgate run for this release.** perfgate times `linalg` kernels only, and this release
> changes no `linalg` file and no `go.mod` / `go.sum` (checked against `v1.51.1`). Its production changes are one new
> file (`vision/glm_ocr_encoder.go`) and a move of `QwenVisionEncoder`'s fused-attention tail, from
> `packedAttentionInto` into a shared `attendPackedInto`, with the `scale` expression moving with it (no operation or its
> order changed). perfgate would time the same binary twice.

STATEMENT: no reachable vulnerabilities in 16/16 modules at c0b402a +dirty (2026-10-02T14:34:19Z). `nobara-pc`
(linux/amd64); the `+dirty` is an untracked, gitignored test fixture directory, not a source change.

### Added — the GLM-OCR vision tower (`vision.GlmOcrVisionEncoder`)

A fourth ViT family beside SigLIP, Qwen2.5-VL and Qwen3.5+: `GlmOcrVisionModel`, the tower of `zai-org/GLM-OCR`. New
exported surface: `GlmOcrEncoderConfig`, `GlmOcrVisionEncoder`, `LoadGlmOcrVisionEncoder(dir, quant)`, and the
encoder's `Embed`, `ForwardViT` (after `post_layernorm`), `ForwardDownsampled` (HF's `last_hidden_state`) and
`Forward`, which takes pre-patchified `pixel_values` `[n_patches, 1176]` in merge-block order exactly as
`Qwen3VisionEncoder` does and returns `[Σ t·h·w / 4, 1536]`, equal to HF's `pooler_output`.

- **What it is:** a 24-block ViT with full attention per image, a biased Conv3d patch embed, a 2D rotary over (row, col)
  at theta 1e4 (half-split `rotate_half`), RMSNorm, **per-head q/k RMSNorm before the rotary**, a SiLU-gated 4096-wide
  biased MLP, a `post_layernorm`, a biased Conv2d `downsample` (one matmul per 2×2 merge block, flattened channel-major),
  and a merger of `proj` → LayerNorm → exact-erf GELU → a SiLU-gated unbiased MLP. There is no learned position table.
- **`validate()` refuses what it cannot run** rather than half-running it: `attention_bias=false`, a non-silu activation,
  a non-axial rope type, a rope theta other than 1e4, and a grid whose height or width is not a multiple of 2.
- **Parity, f32, against transformers 5.12.0 (`GlmOcrVisionModel`, eager attention) on the real checkpoint:** every merged
  row's cosine is at least 0.999999987 on a 1.47 MP page (1,872 merged rows) and 1.0 on a small image, with the same
  `pixel_values` fed to both sides. The committed tiny fixture is held to a relative max|diff| of 5e-6 per stage and
  reads at most 1.6e-6. The gate was shown able to fail: skipping the q/k norm, flattening the downsample patch-major,
  applying the rotary before the q/k norm, and swapping the merger's erf-GELU for the tanh form each turn it red (the
  last reads cosine 0.99999997, which only the relative max|diff| bar catches).
- **`quant=true` (W8A8) is sanity-checked on the tiny fixture only** (worst-row cosine 0.9976) and is **not** gated on the
  real checkpoint; treat it as untested at scale.
- **No other change.** The Qwen towers are untouched except for the move noted in the perfgate exception, and their
  parity tests pass after it.

## [1.51.1] — 2026-10-01

> **PERFGATE EXCEPTION: no perfgate run for this release** (owner decision, 2026-10-01). The one production change is
> one immediate in `quantizeF32AVX2` (`linalg/quant_act_amd64.s`, `0x3F000000` → `0x3EFFFFFF`): no instruction is
> added, removed or reordered, and no register or memory access changes, so perfgate would time the same
> instruction stream twice. No `go.mod` / `go.sum` changed.

STATEMENT: no reachable vulnerabilities in 16/16 modules at 5c144cc (2026-10-01T17:12:34Z). `nobara-pc` (linux/amd64).

### Fixed — amd64's AVX2 int8 quantizer was not bit-identical to the scalar reference (v1.50.2 to v1.51.0)

v1.50.2's `quantizeF32AVX2` rounded half away from zero as `trunc(y + copysign(0.5, y))` in float32. For
y = ±0.49999997 (`nextafter32(0.5, 0)`) the exact sum, 1 − 2⁻²⁵, is a float32 tie that rounds to even, that is to
1.0, so the kernel gave ±1 where the scalar reference (`math.Round`) and arm64's `FCVTAS` give 0. It is the only
misrounded value inside the ±127 clamp. Checked exhaustively over every float32 with |y| < 2³¹: adding 0.5
misrounds 8,388,610 values, every other one beyond the clamp, and adding `nextafter32(0.5, 0)`, which the kernel now
does, misrounds none.

**Reach.** `quantizeRowInt8Core` is shared, so on amd64 the misrounding applied to activation quantization before
every W8A8/W4A8 matmul AND to int8 weight quantization (`QuantizeRowInt8`, `QuantizeRowsInt8`, and anything built on
them at load time). The two answers are equally close (0.49999997 is half a quantization step from both 0 and 1), so
no result got less accurate. What broke is the bit-identity the kernel claimed: amd64 int8 output stopped matching the
scalar path and arm64, and int8 data written on amd64 with v1.50.2–v1.51.0 can differ from the same data written
elsewhere in exactly those elements. goinfer's v0.20.0 release sweep found it: `TestQwen35GGUF_gate`
(Qwen3.6-35B-A3B, Q8_0 loaded as int8, 80 greedy steps against a bf16 golden) fell from argmax 68/80 to 57/80
against its 66 floor on `nobara-pc`. A bisect put it on goinfer's v1.50.2 bump, an adjacent pair, deterministic on
both sides. With this constant patched in, the gate reproduces the pre-v1.50.2 result exactly: 68/80, cosine
0.98740 / 0.99608, every prompt's tokens identical.

- The random-row and corner tests all passed on the broken kernel, because random rows almost never hold that one
  value. A new corner, `every-rounding-boundary`, feeds the float32 just below, at and just above every k+0.5 for
  k = 0..126, in both signs, at scale 1, through the vector path. It fails on the v1.50.2 kernel
  (`q[1] differs: scalar 0 dispatched 1 (row[1]=0.49999997, scale=1)`) and passes with the fix, on `nobara-pc`.
- arm64 is unaffected (`FCVTAS` rounds ties away exactly), and so is every other architecture (scalar).
- No API change.

## [1.51.0] — 2026-09-30

> **PERFGATE EXCEPTION: no perfgate run for this release.** perfgate times `linalg` kernels only, and this release
> changes no `linalg` file and no `go.mod` / `go.sum`. Its production changes are one new file
> (`vision/qwen3_encoder.go`) and a verbatim move of `QwenVisionEncoder.attentionInto`'s body into a shared
> `packedAttentionInto` (no operation or its order changed). perfgate would time the same binary twice.

STATEMENT: no reachable vulnerabilities in 16/16 modules at f119c63 +dirty (2026-09-30T20:19:03Z). `nobara-pc`
(linux/amd64); the `+dirty` is an untracked, gitignored test fixture directory, not a source change.

### Added — the Qwen3.5+ vision tower (`vision.Qwen3VisionEncoder`)

A third ViT family beside SigLIP and Qwen2.5-VL: `Qwen3_5VisionModel`, the tower every released Qwen3.5 / 3.6
checkpoint ships. It is the Qwen3-VL tower with DeepStack removed. New exported surface:
`Qwen3EncoderConfig`, `Qwen3VisionEncoder`, `LoadQwen3VisionEncoder(dir, quant)`, and the encoder's `Embed`,
`Forward` and `ForwardViT`, which take pre-patchified `pixel_values` exactly as `QwenVisionEncoder` does.

- **What differs from Qwen2.5-VL:**
  - a biased Conv3d patch embed;
  - a learned position table, bilinearly resampled per image grid (`align_corners=True`);
  - full attention everywhere, with no windows and so no window reorder to undo;
  - LayerNorm in place of RMSNorm;
  - a non-gated GELU-tanh MLP;
  - a merger that normalizes before the 2×2 merge and uses **erf** GELU.
- **What it refuses:** a checkpoint that declares `deepstack_visual_indexes` (Qwen3-VL proper) fails at load
  rather than half-running.
- **Gate G0 (goinfer P8a, pre-registered).** The real Qwen3.5-0.8B tower was checked against HF f32 on four grids:
  - per-row cosine ≥ 0.999999997 on S1/S2/S3;
  - relative max|diff| 2.7e-6 / 2.0e-5 / 1.7e-5 against a bar of 2e-5, so S2 is at 98% of it.

  The relative max|diff| criterion (pre-registration amendment A1) exists because cosine alone passed a merger
  carrying GELU-tanh in place of erf on the tiny fixture. The new criterion catches that mutation on both the tiny
  and the real tower.
- **Tests.** `TestQwen3VisionEncoder_parity` runs the tiny random tower: two images packed in one call, with
  non-zero biases and non-unit norms. Its checkpoint is gitignored and regenerated by
  `scripts/oracle/pin_qwen35_vision.py`, so it SKIPS on a box that never ran that script.
  `TestQwen3VisionEncoder_realParity` is G0 itself. Both PASS on `nobara-pc` at this commit, alongside the
  untouched Qwen2.5-VL suite.

## [1.50.2] — 2026-09-28

`perfgate` VERDICT: PASS — no regression vs v1.50.0 above each shape's floor — 14/47 shapes resolve the 5.0% class

sensitivity: 14/47 shapes have a floor ≤ 5.0% (the class this gate targets). `nobara-pc` (linux/amd64, Ryzen 7
3700X), idle box, 2026-09-28T20:47Z. A green here is evidence against a regression larger than each shape's floor,
not proof of none. `BenchmarkQuantizeRowInt8/dispatched` (the changed path) is instrumented but BLIND at this
box's noise floor for a same-session single sample — the same shapes independently re-measured warm-cache, N=20000,
read **10.9× / 21.2×** faster at K=1536/K=8960 (goinfer `docs/measurements/cpu-down-vs-gateup-bandwidth-2026-09-28.md`).

STATEMENT: no reachable vulnerabilities in 16/16 modules at bb9c829 (2026-09-28T20:46:43Z)

### Fixed — amd64 vectorizes the activation quantizer with AVX2

`quantizeRowInt8Core`'s two scalar passes (abs/max, then round+clamp) ran on the calling goroutine before every
W8A8/W4A8 fan-out, unvectorized on amd64 (`docs/task-simd-audit.md` S-03's arm64/NEON half shipped 2026-09-03,
`linalg/quant_act_arm64.s`; amd64 was left open). Traced from goinfer's investigation of why its CPU decode's
`down` matmul streams slower per byte than `gate+up`: `down`'s own quantizer runs over `intermediate_size`
(3.4–6.4× `hidden_size`),
where the scalar loop's cost per element is super-linear once a row exceeds L1/L2 — 3.5 → 6.8 ns/element,
independently microbenched. With this release the isolated quantizer reads 8.3–33.7× faster across the same K
range, and goinfer's `down`/`gate+up` decode-time ratio moves from 0.55–0.68 to 0.48–0.49 on all three model sizes
measured (0.5B/1.5B/7B), within 0.02 of the pure byte-ratio floor.

- **Two x86 ISA differences from ARM64, both found and fixed, neither assumed by analogy.** `VMAXPS`'s NaN rule is
  asymmetric (unlike ARM's symmetric `FMAXNM`): the accumulator must be the first Go-listed operand, or a NaN row
  value poisons the running max — caught by the existing `all-nan` corner test on the first attempt, backwards.
  `VCVTTPS2DQ` (truncate to int32) returns one fixed "integer indefinite" value for ANY invalid conversion — NaN or
  overflow alike — unlike ARM's `FCVTAS`, which saturates toward the input's own sign; a naive port would turn
  `+Inf` into `-127` instead of `+127`. Fixed by clamping the float into `[-127,127]` before truncating, so the
  indefinite-value path is never taken for a genuine overflow, with NaN handled separately (an ordered-predicate
  compare + AND, zeroing exactly the NaN lanes).
- **Bit-identical.** The existing architecture-independent `TestQuantizeRowInt8_bitIdenticalToScalar` /
  `TestQuantizeRowInt8_corners` (posinf-in-body, both-inf, nan-is-largest-slot, negzero-scattered,
  exact-ties-tail, all-nan, denormals, `MaxFloat32`, …) now exercise this kernel through the real
  `quantizeRowInt8Core` entry point for the first time on amd64. Two new kernel-level tests mirror arm64's own,
  plus one driving the raw kernel with a genuine ±Inf through an unrelated `inv` (the corner tests above never do,
  since a row containing an Inf collapses `inv` to 0 first). Mutation-checked: corrupting the rounding constant, or
  swapping the ordered/unordered `VCMPPS` predicate, each turn 4 of 5 tests red immediately.
- **No API change.**

## [1.50.1] — 2026-09-28

> **PERFGATE EXCEPTION: no perfgate run for this release.** Every production file it changes is arm64-only. None
> of the 197 non-test files in any package's linux/amd64 build changed since v1.50.0, and no root `go.mod` changed,
> so perfgate on the amd64 reference box would time the same binary twice. On arm64, perfgate's W4A8 benchmarks call
> the f32-scale kernels, which this release leaves unchanged, so it would not reach the changed path either. The
> change was timed directly instead (below: an in-package kernel benchmark, and goinfer's served decode).

STATEMENT: 16 clean, 0 vulnerable, 0 unscanned, of 16. `tools/vulncheck` alone reports 12 clean / 0 vulnerable /
4 unscanned (Apple M1 Pro / darwin, at `2fd6f59`), with the same `gpu/*cuda` darwin-GOOS gap as every prior release.
The four unscanned modules' `go.mod` changed since v1.50.0 only in their `aikit` require (v1.49.0 → v1.50.0, the
v1.50.0 `gpupins --fix`), and the root `go.mod` / `go.sum` are unchanged since v1.49.0. Their dependency graph is
therefore v1.50.0's, whose real-Linux scan (`nobara-pc`, 16/16 clean) still applies; it was not re-run.

### Fixed — arm64 widens binary16 int4 scales with NEON

v1.50.0's arm64 W4A8 paths widened int4 group scales with a scalar loop, once per quad of every M=1 decode matmul.
On an M1 Pro, goinfer's served CPU decode fell to **0.544× / 0.554× / 0.435×** of v1.49.0 (qwen2.5 0.5B / 1.5B /
7B). amd64 (F16C) was unaffected. With this release it reads **1.041× / 1.053× / 1.080×** of v1.49.0, and output is
bit-identical to v1.50.0 (goinfer `docs/tasks/task-cpu-decode-peer-gap-2026-09.md`, "L1 arm64 fix").

- **The widen.** `widenF16` on arm64 (`f16scale_arm64.{go,s}`) widens eight halves per `FCVTL` / `FCVTL2` pair, the
  twin of the amd64 F16C widen, and every widening path on arm64 uses it. The scalar loop remains only for other
  architectures (`f16scale_generic.go`).
- **The decode kernel.** `dotW4A8SplitHalf4RowFoldF16`, the default (folded) M=1 row4 decode kernel, reads binary16
  scales in-kernel. Per group it does one 8-byte load and one `FCVTL` for the quad's four scales, then `FMLA` by
  element in place of four broadcasts. Kernel time is 0.87–0.905× of the f32-scale kernel on four decode shapes; the
  v1.50.0 scalar widen ran 1.40–2.88×.
- **The per-32-activation row4 path** widens each quad with `widenF16` instead of a scalar conversion per element.
- **Tests.** `TestWidenF16_exhaustive` covers all 65,536 binary16 patterns against the scalar oracle. It is the
  widen's only independent check, since the f16 path tests build their reference through `widenF16` itself.
  `TestDotW4A8SplitHalf4RowFoldF16_matchesF32` covers the fused kernel. Hand mutations of both asm files turn them
  red.
- **No API change.**

## [1.50.0] — 2026-09-27

`perfgate` VERDICT: PASS — no regression vs v1.49.0 above each shape's floor — 16/47 shapes resolve the 5.0% class

sensitivity: 16/47 shapes have a floor ≤ 5.0% (the class this gate targets). `nobara-pc` (linux/amd64, Ryzen 7 3700X), idle box, 2026-09-28T06:10Z. A green here is evidence against a regression larger than each shape's floor, not proof of none. Its W4A8 benchmarks call the f32-scale kernels, which this release leaves unchanged; the binary16 path's speed was measured end to end in goinfer (below).

STATEMENT: no reachable vulnerabilities in 16/16 modules at 9867cb7 +dirty (2026-09-28T06:20:35Z)

### Changed — int4 group scales are stored as binary16

A `WeightMat`'s int4 per-group scales are now stored as IEEE binary16: 2 bytes per 32 weights instead of 4. They are
the exact values goinfer's CUDA, Metal and WebGPU backends already serve. On a Ryzen 7 3700X, goinfer's served CPU
decode reads **1.016× / 1.047× / 1.089×** the previous build on qwen2.5 0.5B / 1.5B / 7B (goinfer
`docs/tasks/task-cpu-decode-peer-gap-2026-09.md`, L1).

- **Behaviour changes, no signature changes.**
  - `QuantizeInt4` picks codes against the f32 scale as before, then stores the scale as `F32ToF16` of it, so its
    int4 numerics move by that rounding.
  - `WrapInt4` / `WrapInt4Row4` / `WrapInt4Row4Only` / `RepackInt4SplitHalfInPlace` / `WrapInt4SplitHalfOnly` /
    `RepackInt4Row4InPlace` now **convert** their f32 scales into a new binary16 slice instead of aliasing them.
    They are Deprecated; the `…F16` forms alias.
  - `Int4()` and `Int4Row4()` return the scales widened into a **new slice on every call**. They are Deprecated for
    `Int4F16` / `Int4Row4F16`, which alias.
  - The free f32-scale functions (`MatmulBTW4A8Into`, `MatmulBTW4A8Batch` with `Scales`, `QuantizeGroupsInt4`,
    `DequantizeRowInt4` and the rest) are unchanged, bit for bit.
- **Bit-identity.** Every W4A8 path fed binary16 scales is bit-identical to its f32 path fed the widened values:
  `TestW4A8F16_everyPathMatchesF32` checks every entry point against its own layout's f32 path (M 1–7, per-row and
  per-32 activations, mutation-checked), on amd64 and on arm64 (qemu).

### Added

- `F32ToF16` (round-half-up on the magnitude with carry, overflow to ±Inf, gradual underflow — goinfer's `F16Bits`
  rule, bit for bit), `F16ToF32`, `F32ToF16Slice`, `F32ToF16Scales`, `F16ToF32Slice` (F16C on amd64).
- `WrapInt4F16`, `WrapInt4Row4F16`, `WrapInt4Row4OnlyF16`, `RepackInt4SplitHalfInPlaceF16`, `WrapInt4SplitHalfOnlyF16`,
  `RepackInt4Row4InPlaceF16`, and (arm64) `RepackW4A8Row4ScalesF16` / `RepackInt4Row4ScalesQuadF16`.
- `WeightMat.Int4F16`, `Int4Row4F16`, `Int4ScalesF16`.
- `MatmulBTW4A8F16Into` (every M, per-row or per-group activations), and `W4A8Op.ScalesF16` / `Row4ScalesF16`.
- **Kernels.** amd64 AVX2 + F16C, M < 4: `dotW4A8FoldF16RowAVX2` widens a row's scales eight per `VCVTPH2PS` into L1,
  then runs `dotW4A8FoldAVX2`'s loop (+2.5% compute over f32 when cache-hot, against +6–10% converting per group).
  Every other path (prefill tiles, split-half, VNNI, arm64 row4, per-32 activations, `Row`) widens a row, quad or
  column chunk into a buffer and runs its existing f32 kernel.

## [1.49.0] — 2026-09-26

`perfgate` VERDICT: PASS — no regression vs v1.48.0 above each shape's floor — 8/47 shapes resolve the 5.0% class

sensitivity: 8/47 shapes have a floor ≤ 5.0% (the class this gate targets). `nobara-pc` (linux/amd64, Ryzen 7 3700X), idle box, 2026-09-27T00:20Z. A green here is evidence against a regression larger than each shape's floor, not proof of none.

STATEMENT: no reachable vulnerabilities in 16/16 modules at f684314 +dirty (2026-09-27T00:21:03Z)

### Added (Experimental tier)

- **Q4_K `WeightMat` kind: a GGUF Q4_K tensor multiplied natively, with no re-quantization**
  (`linalg/q4k.go`). A Q4_K tensor is 4-bit and asymmetric: each 32-weight sub-block carries a
  scale and a minimum. Re-quantizing it to the symmetric int4 kind rounds a second time, and that
  second rounding measured as goinfer's int4 quality loss (goinfer
  `docs/tasks/task-int4-weight-quality-2026-09.md`). Keeping Q4_K exact restores qwen2.5-7b's filler
  p10 from 0.306 to 0.992 and phi3-mini's from 0.734 to 0.969.
  - `WrapQ4K(raw, rows, cols)` wraps super-blocks verbatim; `Q4K()` returns them for GPU export.
    `MatmulBT`, `MatmulBTInto`, `Row` and `Kind` ("q4k") dispatch on the kind. Activations are
    always per-32 int8, since a sub-block is 32 weights.
  - Kernels:
    - `dotQ4KGo` is the oracle;
    - `dotQ4KAVX2` (AVX2 + F16C, detected) computes eight groups per FMA. At goinfer's decode fan-out
      it takes 1.2 ms against split-half int4's 1.45 ms at the qwen2.5-7b FFN shape. End to end, CPU
      decode runs at 0.977× today's int4 on qwen2.5-7b, which reads 12% more bytes, and 1.31×
      int8int8 on phi3-mini;
    - the portable Go path elsewhere (arm64 NEON is a later step).
  - `kquant.go`'s native K-quant matmul stays a separate, unwired negative result: its bar was speed
    against W8A8, with Q8_K per-256 activations.
- **`embed.GGUFFile.Q4KRaw(name)`**: a Q4_K tensor's raw super-blocks and dims, aliasing the mapping;
  ok=false for any other type. On a real Q4_K_M file, all 96 Q4_K tensors wrapped this way dequantize
  bit-identically to `RowDequantizer`.

## [1.48.0] — 2026-09-26

> **PERFGATE EXCEPTION: `go run -C tools ./perfgate v1.47.1` returns `VERDICT: FAIL`, and it is an
> instruction alignment artifact on unchanged ViT attention code — not a production regression.**
>
> `nobara-pc` (linux/amd64 Ryzen 3700X, `./linalg`, 6 visits, interleaved working tree vs `v1.47.1`).
> 44 of 47 shapes read flat across all W8A8, W4A8, GEMV, MatmulQKAcc64, MatmulAVAcc64, SoftmaxRowKernels,
> SiLUKernels, and QuantizeRowInt8 shapes. The 3 flagged regressions are `BenchmarkAttendTileFused_expKind/np{576,1024,2048}/contract`
> (Δ=+6.1% to +6.6%, vs derived floors ±2.08% to ±4.60%). The ViT attention code (`linalg/fusedattn.go`)
> and AVX2 exp kernel (`linalg/exp_avx2_amd64.s`) are 100% bit-identical between v1.47.1 and this release
> (`git diff v1.47.1...HEAD linalg/fusedattn* linalg/exp_*` is empty); disassembly confirms identical
> instruction sequences with shifted loop alignment from preceding additive package code.

`perfgate` VERDICT: FAIL — 3 regression(s) vs v1.47.1 across 47 shapes, confirmed on a second measurement — 12/47 shapes resolve the 5.0% class (see PERFGATE EXCEPTION above).

STATEMENT: no reachable vulnerabilities in 16/16 modules at b8f3d63 +dirty (2026-09-26T16:55:58Z)

### Added (Experimental tier)

- **Per-group activation quantization for every W8A8 / W4A8 matmul** (`linalg/actgroup.go`). Every
  W8A8/W4A8 kernel scales an activation row by ONE max/127; a model whose projection inputs carry
  massive outliers loses most of the row to rounding. Measured on Phi-3-mini (goinfer
  `docs/tasks/task-actquant-pergroup-2026-09.md`): down_proj inputs at max/rms ~80-90, per-row int8
  activations take the logit cosine vs f32 to ~0 by position 16; per-32 at int8int8 restores p10
  0.973 / 0.998 on goinfer's gate prompts (filler / prose), though 0.930 on a close variant of the
  filler prompt: the outlier damage is removed, the model's sensitivity to such inputs is not. Selected per call by group size (0 = per-row, the default and unchanged):
  - `Workspace.SetActQuantGroup(g)` / `ActQuantGroup()`: per workspace, the per-model mechanism;
  - `WeightMat.SetActQuantGroup(g)` / `ActQuantGroup()`: stamped on the weight, honoured by the
    WeightMat methods when the workspace sets none, and readable by a consumer driving the free
    functions;
  - `SetActQuantGroup(g)` / `ActQuantGroup()`: process-wide, for experiments and tests;
  - `QuantizeActivationsGroupedInto`: the per-group quantizer (each group is the per-row core itself:
    same rounding, clamp and zero convention).

  Kernels: the M=1 W4A8 decode kernels (amd64 split-half AVX2, arm64 row4 with the S-05 fold on or
  off, canonical `dotW4A8` everywhere) run unchanged, fed combined `wScale[g]*aScale[g]` per group;
  M>1 loops them per activation row. W8A8 gets `dotI8Scaled32AVX2` and 2-column register-blocked
  `dotI8Scaled32x2AVX2` (per-32 int32 partials, scaled and accumulated in f32; portable Go elsewhere).
  Batched activation fanout (`matmulW8A8GroupedBatch` in `MatmulBTW8A8Batch`) quantizes activations once
  and fans out under one thread barrier across all ops in a batch. A plain-Go reference
  (`matmulW4A8GroupedRef`, `matmulW8A8GroupedRef`) covers other group sizes and is the tests' oracle.
  Every entry point goinfer reaches is hooked: `MatmulBTW8A8Into/Batch`, `MatmulBTW4A8Into/Batch`,
  `MatmulBTW4A8Row4Into`, and `WeightMat.MatmulBT/MatmulBTInto/MatmulBTW4A8Into`.
- **`SetInt4WeightScheme("fullrange" | "mse")`** (`linalg/int4scheme.go`): int4 weight-quantizer
  candidates in the same format (decode `(nibble-8)*scale`, no kernel change). The default `max/7`
  rule uses 15 of 16 levels; `fullrange` is Q4_0's signed-extreme/-8 rule, `mse` a per-group
  least-squares scale search. Reconstruction error on N(0,1): 37.06 default, 29.47 fullrange, 26.11
  mse. Output quality is model-dependent: neither passed goinfer's pre-registered forward-quality gate
  (large gains on some families, regressions on others), so the default is unchanged.

## [1.47.1] — 2026-09-24

`perfgate` VERDICT: PASS — no regression vs v1.47.0 above each shape's floor — 11/47 shapes resolve the 5.0%
class (`nobara-pc`, linux/amd64 Ryzen 3700X, `./linalg`, 6 visits, interleaved `2b817be` vs v1.47.0; box at load
~1–2.6, shared with another session — a first run at load ~2–3 came back INCONCLUSIVE/BLIND, 0/47). This does not
cover the changed kernel: the 3700X has no AVX-512, so every instrumented W4A8 shape ran the unchanged AVX2 path.
The fix removes one FMA and one VMULPS per 32-element group from the VNNI loop and adds a VPSLLD + VPSUBD; its
speed on real VNNI hardware is unmeasured.

**Executed on AVX-512 VNNI+VL instructions** — under Intel SDE 10.13.1 (`sde64 -icx`, Ice Lake) on `nobara-pc`
(Ryzen 3700X, which has no AVX-512 of its own), since neither project box can run them natively and this
release's CI runner happened not to have them (`hasAVX512VNNIVL=false` in its log): every `TestAVX512VNNI*`
test and `TestMatmulBTW4A8_MConsistent` pass on the fixed kernel; the new
`TestAVX512VNNI_dotW4A8FoldAVX512VNNI_centersInInt32` FAILS against the v1.47.0 kernel (16 cases, values
identical to the exact Go model used to design the fix); and goinfer's `TestInt4_forwardParity` fails on
v1.47.0 with CI's exact digits and passes on this release (15 fixtures).

STATEMENT: `tools/vulncheck` on `nobara-pc` (linux/amd64, go1.27.0) at `2b817be` —
**no reachable vulnerabilities in 16/16 modules.**

### Fixed

- **The AVX-512 VNNI W4A8 dot now applies its centering correction in int32** (`linalg/dot_w4a8_avx512vnni_amd64.s`).
  `dotW4A8FoldAVX512VNNI` computes Σ(nib−8)·act as Σnib·act − 8·Σact, and folded the two terms into two
  separate f32 accumulators, combining them only at the end. Each carried the uncentered magnitude while
  their difference is the small centered dot, so f32 rounding on the two large terms did not cancel. It
  passed this repo's single-dot tests (relative 1e-5) but compounded through a forward pass: goinfer's int4
  forward goldens came out up to **3.2e-3 per logit** from the AVX2 path on VNNI hosts, and
  `TestInt4_forwardParity/nemotron-tiny` failed on GitHub's AVX-512 runners. Now `accDot − 8·accSum` is
  formed exactly in int32 (VPSLLD + VPSUBD), converted once and folded into one accumulator — the AVX2
  kernel's structure. Measured with an exact Go model of each kernel on an AVX2 host (no AVX-512 hardware
  was available): the same 26-fixture comparison drops to **1.2e-7** (f32 ULP noise from the lane layout),
  and the model of the pre-fix kernel reproduces goinfer's CI failure to all 16 printed digits. One FMA and
  one multiply fewer per group. The two tiers are still not bit-identical (4-byte VPDPBUSD lanes vs
  VPMADDWD pairs), so the AVX2 tile and split-half kernels still decline on VNNI hosts. New regression test
  `TestAVX512VNNI_dotW4A8FoldAVX512VNNI_centersInInt32` (runs only on AVX-512 VNNI+VL hosts — i.e. CI),
  whose checks were verified to FAIL against the pre-fix kernel's model (16/24 cases, by 1.5–12× the bar)
  and pass against the fix's.
- **`linalg.SetW4A8RowFold` / `W4A8RowFold` are now declared portably** (`linalg/quant_w4a8_fold.go`).
  v1.47.0 declared them inside an `//go:build arm64` file, so a consumer referencing the toggle
  from an untagged file failed to compile on linux/amd64 (goinfer's `TestR9_s05FoldAB`, CI run
  35763888743) — an exported symbol that exists on one architecture is a defect even in the
  Experimental tier. On non-arm64 the toggle is inert (set, readable, consulted by nothing); the
  arm64 behaviour is unchanged.

## [1.47.0] — 2026-09-22

`perfgate` VERDICT: PASS — no regression vs v1.46.0 above each shape's floor — 30/45 shapes
resolve the 5.0% class (Apple M1 Pro, `./linalg`, 6 visits, interleaved working tree vs v1.46.0;
box at load ~2.3–2.9, not idle). Every instrumented shape reads flat — and the one kernel this
release changes is NOT among them: `BenchmarkW4A8_CanonicalVsSplitHalf`, the row the instrument
set names as "the int4 decode kernel", existed only under `//go:build amd64`, so on an arm64 box
perfgate's PASS carried no row for the arm64 row4 decode kernel at all (a gate vouching for less
than it reads as — `docs/task-simd-audit.md` S-09's class). This release adds the arm64 twin of
that benchmark (same name, so the instrument regex is unchanged); perfgate reports it "new — no
baseline" this time and judges it from the next tag on. The changed kernel's own numbers are the
harness rows under Added (1.284–1.290× hot, 1.268–1.296× streamed), not a perfgate verdict.

STATEMENT: `tools/vulncheck` on this release's darwin machine (Apple M1 Pro) reports
**INCOMPLETE — 12 clean, 0 vulnerable, 4 unscanned, of 16** — the 4 are
`gpu/anncuda`/`gpu/enccuda`/`gpu/qwencuda`/`gpu/visioncuda`, whose `//go:build linux` tag
`govulncheck` cannot resolve packages under on darwin (the same pattern as every prior release).
Cross-checked on real Linux hardware (`nobara-pc`, linux/amd64, go1.27.0, a fresh worktree of
the pushed prep commit `63c6060`): all four build and scan clean —
**STATEMENT: no reachable vulnerabilities in 16/16 modules at 63c6060.**

### Added

- **arm64 W4A8 decode kernel: the −8 centering folded into the SDOT accumulator's initial value**
  (`docs/task-simd-audit.md` S-05). `dotW4A8SplitHalf4RowFold` (`linalg/dot_w4a8_fold_arm64.s`) is
  the M=1 row4 kernel with both per-row `VSUB.16B` removed — 9 → 7 SIMD µops per row-group — and
  `w4a8LaneCorrNeg8` computes the per-lane activation sums × −8 once per activation row (two SDOTs
  per group, 0.008–0.042% of a projection). `MatmulBTW4A8Row4Into` — the path every row4-resident
  int4 tensor takes at M=1 — dispatches it by default. **Bit-identical** by the int32 identity
  `Σ(nib−8)·act = Σnib·act − 8·Σact`: exact `==` gates against both the kernel it replaces and the
  canonical `dotW4A8FoldSDOT` (nGroups 1..20 + 48/280, random and extreme activations) and at the
  dispatch (serial and six-way, both production projections); mutation-checked (a wrong constant
  and a one-ULP perturbation both go red); every new `SDOT`/`SCVTF` word cross-checked against
  clang's assembler (14/14). Measured on `apple-m1pro`: **1.284–1.290× on the hot kernel,
  1.268–1.296× single-core DRAM-streamed** (42.4 → 53.8 GMAC/s at 1536×8960), 1.04–1.07× at six
  workers; goinfer measures **~1.05–1.10× on the 1.5B CPU decode token** (15/15 ABBA pairs).
- **`linalg.SetW4A8RowFold` / `linalg.W4A8RowFold`** (Experimental tier): select the fold kernel
  (default) or the pre-S-05 kernel for the M=1 row4 path. Numerically inert — the two are
  bit-identical — so this exists for same-process A/B measurement only.
- **`Workspace`** gains an int32 scratch for the correction; no API change.
- **arm64 `BenchmarkW4A8_CanonicalVsSplitHalf`** (`linalg/w4a8_perfgate_arm64_bench_test.go`): the
  perfgate instrument row for the int4 decode kernel now exists on arm64 too — hot canonical vs
  row4 (fold) and a 12-matrix DRAM-streamed cold arm through the real entry points, serial. First
  reading on the M1 Pro: hot 24.5 → 57.3 GMAC/s, cold 24.1 → 53.9. No baseline this release
  (see the VERDICT note); judged from the next tag on.

### Unchanged on purpose

- The M>1 tile (`dotW4A8Row4Tile4x4`) and the batched q‖k‖v span keep the pre-S-05 kernel: the
  tile's own fold (96 → 72 µops, 1.33× counted in the S-01 read-back) is the same identity applied
  to a different loop and is filed, not built; the batched span is opt-in and parked in goinfer.
- amd64: nothing — the fold is an arm64 SDOT-lane argument.

## [1.46.0] — 2026-09-20

`perfgate` VERDICT: PASS — no regression vs v1.45.1 above each shape's floor — 25/45 shapes
resolve the 5.0% class (Apple M1 Pro, `./linalg`, 6 visits, interleaved working tree vs
v1.45.1). This release's new grouped kernels are additive (new files; nothing existing
changed), so every instrumented shape — including the EXISTING ungrouped
`BenchmarkMatmulQKAcc64`/`BenchmarkMatmulAVAcc64` (the per-head kernels the new grouped
ones sit alongside, not replace) — reads flat, as expected; perfgate's fixed instrument set
does not include the new kernels' own `BenchmarkMatmulQKAVGroupAB`, whose 1.53-2.39×
grouped-vs-per-head win is reported above under Added instead.

STATEMENT: 16 clean, 0 vulnerable, 0 unscanned, of 16. `tools/vulncheck` alone on this
release's darwin machine (Apple M1 Pro) reports 12 clean/0 vulnerable/4 unscanned — the 4
are `gpu/anncuda`/`gpu/enccuda`/`gpu/qwencuda`/`gpu/visioncuda`, whose `//go:build linux`
tag `govulncheck` cannot resolve packages under on darwin (matches every prior release's
identical pattern). Cross-checked on real Linux hardware this release (`nobara-pc`,
linux/amd64, go1.27.0, govulncheck@v1.7.0, fresh fetch of `af926e3`): all four build clean
and `govulncheck` reports no vulnerabilities in any of the 16 modules.

### Added

- **`linalg.MatmulQKAcc64Group` / `linalg.MatmulAVAcc64Group`** — grouped, float64-accumulating
  QK/AV attention kernels that share one KV head's K/V load across all `G` query heads instead
  of reloading it per head (goinfer R13, `docs/tasks/red-october.md`). The pure-Go grouped
  kernels are the oracle and the fallback for any `G`; arm64 additionally carries a hand-written
  NEON port for `G=6` (the real GQA group size a 1.5B-class model uses), following the same
  lane-per-output convention as the existing per-head `attn_acc64_arm64.s` kernels. Gate 1
  (528+ cases, raw-bit equality against `G` separate per-head calls, `G` in
  `{1,2,4,6,7,8}`, an adversarial NEON-vs-Go sweep) is green.

  Found and fixed a real bug during development, not shipped: the NEON QK kernel's store-phase
  narrowing initially reused registers V16/V17 as scratch (copied from the per-head kernel's own
  convention), but in the grouped kernel those are live accumulators for query `g=4`'s key-pairs
  0/1 — `g=3`'s store step was silently clobbering `g=4`'s not-yet-read accumulators.
  Root-caused via progressive isolated-probe bisection (register-choice, zeroing, an isolated
  FMLA, then increasingly complete replicas of the real instruction sequence) before finding the
  actual collision; caught by gate 1 before any release, not by a user report.

  `BenchmarkMatmulQKAVGroupAB` (G=6, hd=128, nKV=2): the grouped kernel is **1.53-2.39× faster**
  than `G` separate per-head calls at depth {130, 2048, 8192} — reversing an earlier pure-Go-only
  negative result, which undercounted the design because a pure-Go grouped kernel cannot match
  the existing per-head kernels' hand-tuned NEON register allocation; the win only appears once
  the grouped kernel is ALSO hand-tuned NEON, not a pure-Go vs. hand-tuned-NEON comparison.

  New surface, tuning-driven (the NEON port's register allocation is hand-tuned per `G`) — listed
  Experimental in README.md's stability tiers, alongside `MatmulBTAcc64` (the ungrouped `Acc64`
  kernel it shares its reassociation-error motivation with).

## [1.45.1] — 2026-09-17

> **PERFGATE EXCEPTION: no perfgate run for this release.** The entire diff from v1.45.0 is
> one line in `tools/consumergate/classify.go` (a build-time module-classification map) —
> zero production code changed, so v1.45.0's own perfgate PASS still describes the current
> tree exactly. Re-running the interleaved A/B benchmark would measure the same binary twice.

STATEMENT: 16 clean, 0 vulnerable, 0 unscanned, of 16 — unchanged from v1.45.0. `tools/vulncheck`
alone reports 12 clean/0 vulnerable/4 unscanned (Apple M1 Pro/darwin; the same
`gpu/*cuda` darwin-GOOS gate as every prior release). This release's entire diff is one line
in `tools/consumergate/classify.go`, touching none of the 4 gated modules or anything
affecting their dependency graph, so v1.45.0's real-Linux-hardware cross-check
(`nobara-pc`, all four build clean, `govulncheck` reports no vulnerabilities) still applies
unchanged and was not re-run.

### Fixed

- **`tools/consumergate` failed the `v1.45.0` tag** (`consumer-resolution` workflow, both
  macos and ubuntu legs) — `bb9f045` added `gpu/webgpu` without registering it in
  `classify.go`'s published/internal map, so `classifyTree`'s enumeration correctly refused
  to call an unclassified module a pass (the mechanism working as designed: "every go.mod
  must be listed... so it cannot skip the gate"). `release-gate` had already gone green on
  that push since it doesn't run `consumergate` — that check is the separate tag-only
  workflow, so this surfaced only after the tag was already pushed. `v1.45.0` is immutable;
  per this repo's own convention for exactly this situation (RELEASING.md's gpu-submodule
  section: "a red run cannot unpublish an immutable tag... the fix is a follow-up tag"),
  fixing forward here rather than moving the tag. `gpu/webgpu` is classified `published` —
  its own commit message says it's meant for `goinfer/gpu` or a future dispatch layer to
  consume, the same role the eight existing GPU backend modules play, even though (unlike
  those eight) it has no dependency on `aikit`/`aikit/gpu` and sits outside the `gpupins`
  pin invariant entirely. Verified: `go run -C tools ./consumergate --tag v1.45.0` passes
  locally with the fix applied — the exact command and tag the tag workflow failed on.

## [1.45.0] — 2026-09-17

`perfgate` VERDICT: PASS — no regression vs v1.44.0 above each shape's floor — 21/45 shapes
resolve the 5.0% class (Apple M1 Pro, `./linalg`, 6 visits, interleaved working tree vs
v1.44.0).

STATEMENT: 16 clean, 0 vulnerable, 0 unscanned, of 16. `tools/vulncheck` alone reports 12
clean/0 vulnerable/4 unscanned (Apple M1 Pro/darwin) — the 4 are `gpu/anncuda`/`gpu/enccuda`/
`gpu/qwencuda`/`gpu/visioncuda`, gated out by their `//go:build linux` tag on darwin (not a
CUDA-toolchain requirement — see v1.44.0's identical finding). Cross-checked on real Linux
hardware this release too (`nobara-pc`, linux/amd64, fresh clone at `faf2432`, matching HEAD
exactly): all four build clean and `govulncheck ./...` reports "No vulnerabilities found" —
relevant since `gpu/visioncuda` was itself touched this release (gofmt + an errcheck
exclusion, `dde15c0`). New this release: `gpu/webgpu` scans CLEAN directly (no build-tag
gate — it has no dependency on the root module or `gpu`).

### Added

- **`gpu/webgpu`: a WGSL compute shader library** (tiled f32/W8A8 GEMM, workgroup
  LayerNorm/RMSNorm, GELU/SiLU, online-softmax attention) — shader source only, structurally
  tested (online-softmax shape, micro-tile accumulators, fused-reduction norms), no
  dependency on the root module or `gpu`. The original submission paired these shaders with
  a `Backend` that registered itself via `encoder.RegisterBackend("webgpu")` but only ever
  called the CPU `linalg.MatmulBT` — a stub silently claiming GPU dispatch, and a second
  registration point contradicting `encoder/backend.go`'s documented architecture that the
  real dispatch backend lives only in the opt-in `goinfer/gpu` module. Stripped before
  landing; this ships as source for `goinfer/gpu` or a future real dispatch layer to consume,
  not as a working backend.
- **`gpu`: `attention_tiled`/`attention_seg_tiled` wired into `visioncuda`/`qwencuda`'s (CUDA)
  and `visionmetal`/`qwenmetal`'s (Metal) production `attn()` dispatch**, gated on
  `AttentionTiledEligible(hd)` plus the measured `AttentionTiledMinNP=3072` np/seq crossover
  (RTX 2070 SUPER: 352ms vs 416ms tiled-vs-untiled). The original submission applied the
  crossover only at the CUDA ViT call site and switched the other three purely on head-dim
  eligibility, which would have routinely picked the kernel documented as slower for Qwen's
  sub-3072 window-attention segments — fixed before landing. CUDA side re-validated on real
  RTX 2070 SUPER hardware after the fix: parity/repeatability/graph-capture suites all green,
  cosine 1.0.

### Fixed

- **The Metal half of the tiled-attention wiring above didn't compile.** `gpu/visionmetal`
  and `gpu/qwenmetal` reference `gpu.AttentionTiledMinNP`, but that constant existed only in
  `gpu/cuda_vit.go` (`//go:build linux`) — undefined on darwin, the only platform Metal runs
  on. Caught by CI (cgo-free build, golangci-lint, govulncheck package loading all red) and
  fixed by mirroring the constant into `gpu/metal_vit.go` (`//go:build darwin`); same push
  also caught gofmt drift left over the original submission's full diff (`cuda_vit.go` and
  three test files) and an errcheck finding on `visioncuda/encoder.go`'s CUDA-graph teardown
  discard (same release-not-flush shape `gpu/cuda.go`'s own `Graph.Close` already gets an
  exclusion for), fixed the same way.
- **Reusing CUDA's crossover on Metal would have shipped a real regression.** Once the build
  fix above landed, the tower-level parity gates and the standalone kernel test that
  `attention_tiled`'s own doc comment said still needed running on real Apple hardware were
  run for the first time: parity is clean (SigLIP cosine 1.0, worst Δ 9.54e-07; Qwen cosine
  1.0, worst Δ 1.13e-06 / 5.91e-08) and the kernel itself is correct in isolation (Δ 5.36e-07
  vs double-precision CPU, Δ 4.47e-07 vs production Metal attention) — but a new
  `BenchmarkMetalAttention` (mirroring the existing CUDA one, since nothing measured the
  Metal crossover before this) found `attention_tiled` **slower** than untiled `attention` at
  every shape tested, np=729 through np=4096 (1.46–1.85×, `apple-m1pro`) — the opposite of
  CUDA, where it wins above np=3072. As wired, any Metal tower with np≥3072 would have
  silently dispatched to the slower kernel. Added `AttentionTiledEnabledOnMetal` (`false`,
  with the measurement in its doc comment) and gated both Metal call sites on it —
  `attention_tiled` is never dispatched on Metal now, pending a real shape where it wins. The
  kernel and `AttentionTiledEligible`/`AttentionTiledDispatch` are unaffected and stay tested;
  only the dispatch decision changes. CUDA's wiring is untouched.

## [1.44.0] — 2026-09-16

`perfgate` VERDICT: PASS — no regression vs v1.43.0 above each shape's floor — 13/45 shapes
resolve the 5.0% class (Apple M1 Pro, `./linalg`, 6 visits, interleaved working tree vs v1.43.0;
first attempt came back INCONCLUSIVE — 2 apparent regressions in `BenchmarkSiLUKernels` did not
reproduce on the gate's own second-measurement check — re-run clean).

STATEMENT: 15 clean, 0 vulnerable, 0 unscanned, of 15. `tools/vulncheck` alone reports 11
clean/0 vulnerable/4 unscanned (Apple M1 Pro/darwin) — the 4 are `gpu/anncuda`/`gpu/enccuda`/
`gpu/qwencuda`/`gpu/visioncuda`, whose `//go:build linux` tag `govulncheck` can't even resolve
packages under on darwin (matches v1.43.0's identical pattern). Cross-checked on real Linux
hardware this release (`nobara-pc`, linux/amd64, go1.26.5, govulncheck@v1.7.0, fresh clone at
`93ab0e2`): all four build clean and `govulncheck ./...` reports "No vulnerabilities found" in
every one — they were never actually unscannable, only unreachable from a darwin-only gate.
No CUDA toolkit involved or needed: all four are pure Go (`purego` CUDA-driver bindings +
embedded precompiled PTX), so the GOOS tag was the only barrier.

### Fixed

- **`hybrid.Retriever.Query`'s inlined RRF fast-path lost score-summing for a key repeated
  within a single input ranking.** The rewrite that replaced `fuse.RRF`/`fuse.Keys` with an
  inlined accumulate-by-key loop (avoiding the closure/interface overhead of `fuse.Keys` per
  hit) checked for an existing entry before appending in the `lex` loop but not in the `den`
  loop, in both the small (linear-scan, total≤64) and large (hashmap) branch — so a ranking
  that repeats a key got two entries with its score split across them instead of one summed
  entry. `DenseIndex`/`LexicalIndex` are caller-supplied interfaces (not guaranteed
  duplicate-free the way this repo's own `ann`/`bm25` implementations happen to be), so this
  was reachable for any caller's own index type, silently. Fixed to mirror the `lex` loop's
  existing-key check in both branches; added `TestRetriever_dedupsRepeatedKeyWithinOneRanking`
  (both branch sizes, checked against hand-wired `fuse.RRF`) — nothing previously exercised
  this shape.

### Changed

A large batch of Gemini-suggested kernel/allocation optimizations across the compute path,
reviewed file-by-file (build+vet+full suite, plus targeted bit-identity/differential tests
against pre-diff references for every change that reorders arithmetic or touches packed-byte
addressing) before merge. Two proposed changes were re-benchmarked and reverted after showing
zero measured effect (see `docs/internal/cpu-acceleration.md`'s "unroll-by-4 for bounds-check
elimination" negative-result note); everything below shipped.

- **`late.MaxSim`: pair query tokens through `Dot2x8` on arm64.** Doc reads are now amortized
  across a pair of queries instead of once per query. NOT bit-identical to the per-pair `Dot`
  (a second, compounding ~1-ULP reassociation source alongside the existing 8-doc-row
  batching); `TestMaxSim_batchedMatchesPerPair` gates it, plus new even-query-count and
  cross-query-contamination checks. Measured (`apple-m1pro`, `BenchmarkMaxSim`, nQ=32, d=128,
  n=5): nDoc=64/256/1024 all **−43% to −47%** latency (`p=0.008`), zero allocations before and
  after.
- **`linalg.HammingRows`: NEON kernel for arm64, for the two real production shapes
  (`words==4`/dim 256, `words==12`/dim 768).** Measured **~3×** over the already
  word-count-specialized generic Go path (`apple-m1pro`, n=100k: 56µs vs 177µs at d256, 163µs
  vs 535µs at d768). Caught and fixed a real bug during review: the `.s` file's general
  (arbitrary-words) entry overflows its 8-bit-per-NEON-lane popcount accumulator once
  `words>=64` (dim>~4032) — confirmed via a differential test with maximally-differing input
  (words=64 wrapped 4096 to 0) — so the dispatcher only calls the NEON path for words==4/12 and
  falls back to the portable, overflow-free Go path otherwise; the buggy general path is left
  in place but annotated unreachable pending an accumulator fix.
- **`bm25.TokenizePlain`: byte-level rewrite** (256-entry ASCII lookup table, stack buffer for
  short lowercased tokens), avoiding `strings.Builder` for the common case. Verified
  bit-identical to the previous rune-ranging implementation across 20k randomized fuzz cases
  plus targeted edge cases (64-byte stack/heap boundary, invalid UTF-8, ASCII↔non-ASCII
  transitions within a token).
- **`chunk`: single-pass markdown scanner, exact line-start precompute.** `scanner.go`'s
  two-pass range-then-classify scan merges into one pass; `markdown.go`'s setext-boundary
  detection and `prevSplit`/`splittable` computation each merge into one pass (the latter with
  a stack-buffer fallback); `lines.go` replaces append-based `lineStart` with an exact upfront
  count. Verified against the pre-diff logic via ~9M combined fuzz executions, zero
  discrepancies. Also drops `splittablePositions`, dead since `prevSplit` was inlined.
- **`embed.DequantizeRowInt8`, `linalg.QuantizeGroupInt4Row`/`DequantizeRowInt4`: restructured
  int4/int8 (de)quant.** `QuantizeGroupInt4Row`'s nibble-packing loop splits into
  peel-odd-start/paired-write/trailing-single phases instead of one per-element
  read-modify-write; `DequantizeRowInt4` gains an 8-wide unrolled fast path. Verified
  bit-identical to the pre-diff version across 13 group sizes (including odd) × 20 column
  counts, plus a round-trip through both functions together. `DequantizeRowInt8` now delegates
  to the existing `dequantRowInt8` dispatcher instead of duplicating its loop.
- **`linalg`: int4 repack family (`RepackInt4SplitHalfRow`, `RepackInt4Row4Quad`,
  `repackSplitHalf4RowBlock`) now share one `repackSplitHalfGroup` primitive** instead of each
  inlining `canonicalNibble`-based nibble extraction (and `repackSplitHalf4RowBlock` drops an
  intermediate per-row buffer + copy). Verified bit-identical to the old logic: 5000
  randomized trials on the group primitive plus row-level checks at 5 K values.
- **`linalg`: fused softmax scale+max.** `SoftmaxRowScaledContractInto` finds the post-scale
  max during the same pass that applies the scale, instead of a separate pass followed by
  softmax re-scanning for max; every `softmaxRowContract*` variant (generic, AVX2, NEON) splits
  into "find max" + a "...WithMax" entry point. Verified bit-identical to the unfused two-pass
  form across sizes 1..2048, including in-place aliasing.
- **`encoder`: per-worker attention scratch.** The head-parallel fan-out now indexes a
  per-forward `scratch.workerScratch` slice instead of round-tripping each worker's buffers
  through a package-level `sync.Pool` (the old pool path, now unreachable, removed). Verified
  bit-exact against the serial path under `-race` across worker counts that don't evenly
  divide the head count.
- **`ann`, `internal/accum`, `sparse`, `topk`, `chunk`, `encoder`, `vision`: assorted
  bounds-check-elimination hints, `clear()` builtin swaps, 4-wide unrolls of order-preserving
  reductions (RoPE, LayerNorm/RMSNorm, MLP bias/residual, mean pooling), and allocation
  reductions** (`topk.Selector.Reset`/`Extract` + pooling in `sparse.Index.Query`,
  `internal/accum.mergeTwo`'s direct-index merge, stack-buffer scratch in `sparse.scoreQuery`
  and `bm25.TokenizePlain`). All verified bit-identical/behavior-preserving against the
  existing suite plus targeted differential tests where the existing suite didn't already
  cover the change tightly (see individual commits for specifics per file).
- **`docs/internal/cpu-acceleration.md`** updated with the K=1024/dequant (already in
  `[1.43.0]`), `late.MaxSim`, and Hamming NEON entries, plus the unroll-for-BCE negative
  result. **`docs/gemini-optimizations-2026-09-16.md`** added: the source optimization-wave
  summary, corrected against two entries that didn't survive review (see above).

## [1.43.0] — 2026-09-14

`perfgate` VERDICT: PASS — no regression vs v1.42.0 above each shape's floor — 23/45 shapes
resolve the 5.0% class (Apple M1 Pro, `./linalg`, 6 visits, interleaved working tree vs v1.42.0).

STATEMENT: INCOMPLETE — 11 clean, 0 vulnerable, 4 unscanned, of 15 (Apple M1 Pro/darwin). The 4
unscanned are `gpu/anncuda`/`gpu/enccuda`/`gpu/qwencuda`/`gpu/visioncuda` — CUDA-only submodules
`govulncheck` cannot analyze without a Linux+CUDA toolchain; matches this repo's own precedent
(v1.25.0 shipped the same "11 clean/0 vulnerable/4 unscanned" pattern for the same reason).

### Fixed

- **`gpu.Queue.Run1DBatchTG` (and its `Run1DTG` twin, which delegates to it) allocated an
  `NSAutoreleasePool` without pinning the calling goroutine to its OS thread first — the one G22
  guard every sibling dispatch helper (`Run1D`, `Run2D`, `Run1DBatch`) already carries.** An
  `NSAutoreleasePool` is per-OS-thread; if Go migrates the goroutine between the pool's alloc and
  its drain, draining on a different thread than the one that pushed it is undefined behaviour —
  observed elsewhere in this codebase as an intermittent SIGSEGV (fault 0x10) inside
  `objc_msgSend`, with the crash site moving between runs. The only production caller
  (`qwenmetal.ForwardViT`) happened to pin the OS thread for its whole forward already, masking
  the gap; a caller that does not (goinfer's own Metal batch-k benchmark harnesses, and
  `gpu`'s own `metal_vit_test.go`, which had grown a manual `run1dTG` wrapper specifically to work
  around this) was exposed to it. Found via goinfer's `docs/audit-metal-2026-09-12.md` C-05.
  Fixed by adding the same two lines (`runtime.LockOSThread()` / `defer
  runtime.UnlockOSThread()`) every sibling has — `LockOSThread` nests, so an already-pinned caller
  (`ForwardViT`) is unaffected. Verified: `go test ./gpu/` green (`TestMetal_vitAttentionSeg`
  exercises `Run1DTG` on the exact kernel `ForwardViT` dispatches), `go vet -tags metal ./gpu/...`
  and `gofmt` clean.

- **`gpu/qwenmetal`'s ForwardViT batches a block into ONE command buffer, ported from
  `gpu/visionmetal`'s own M-13 fix.** Every op was its own `Queue.Run1D`/`Run1DTG`/`Run2D` —
  commit, wait, drain a pool — 17-22 dispatches per block, 544-704 over a 32-block tower, a submit
  floor of roughly 136-176 ms/image before any arithmetic (≥ the CPU tower's own recorded 157 ms).
  `ForwardViT` now opens one `gpu.Encoder` per block (patch embed gets its own) and appends every
  dispatch to it, so a forward costs one command buffer per block instead of 17-22. The three
  shared scalar buffers (`s0`/`s1`/`s2`/`epsBuf`/`scaleBuf`, safe only because each `Run1D`
  committed and waited before the next write) are replaced with visionmetal's per-dispatch ring
  (`iv`/`fv`, reset once per command buffer) — a shared slot would hand every dispatch in a batch
  the LAST value written, not its own. Found via goinfer's `docs/audit-metal-2026-09-12.md` M-15.
  Batching is scoped per BLOCK, not per whole forward: the conditional `segS`/`segE` host
  re-upload (window vs. full attention bounds) must land before the command buffer containing
  that block's `AttentionSeg` dispatch opens, so a per-block boundary is the only safe
  granularity. Verified with a deliberate TDD check (temporarily dropping the ring reset):
  `TestQwenMetal_parityWithCPU` immediately panicked on ring exhaustion rather than silently
  corrupting results — confirming the panic-on-exhaustion design actually fires; restored, green.
  `go test -tags metal -race ./gpu/qwenmetal/...` green (`TestQwenMetal_parityWithCPU`: cosine
  1.000000000 vs CPU on both ViT and merged output; `TestQwenMetal_repeatable`: 4 forwards on
  reused scratch bit-identical; `TestQwenMetal_fixtureExercisesBothAttentionKinds` confirms the
  fixture genuinely exercises both window and full attention, so the segS/segE scoping is real
  coverage, not vacuous), `go vet -tags metal`, `gofmt`, and staticcheck all clean.

- **`gpu.gemm_w8a8_reg`: register-blocked, packed-word int8 GEMM for Metal, porting CUDA's
  already-shipped `gemm_w8a8_reg` (audit M-12).** `gemm_w8a8_tiled` computes one output per
  thread with byte-granular threadgroup staging — 32 threadgroup loads per 4 MACs, the same
  LSU-bound shape CUDA's own M-12 measured at 7% of its dp4a roof and retired from the ANN path;
  the retirement never reached the ViT path, where every int8 projection still ran it. The new
  kernel stages packed `int` words (four int8 lanes) instead of `char`, and each thread owns a
  4×4 register micro-tile, so the 8 shared words loaded per k-step feed 16 four-lane MACs instead
  of 1. MSL has neither a `simdgroup_matrix` int8 form nor a hardware dp4a intrinsic (unlike
  CUDA), so a `dp4a_manual` helper unpacks each packed word via arithmetic right-shift
  (sign-extending each byte, matching the little-endian packing both platforms share) and sums
  the four lane products in scalar registers — still a 4× cut in threadgroup-memory traffic per
  operand loaded even without a hardware 4-way MAC. `GEMMW8A8Plan` (the Metal twin of
  `cuda_vit.go`'s function of the same name) routes to it when `K%16==0` (M and N free — edge
  tiles stage zeros and skip their stores, so SigLIP-so400m's N=4304 MLP width, a multiple of 16
  but not 64, still takes the fast path); everything else falls back to `gemm_w8a8_tiled`. Wired
  into both `gpu/visionmetal` and `gpu/qwenmetal`'s int8 projections in place of the previously
  hardcoded tiled kernel. Found via goinfer's `docs/audit-metal-2026-09-12.md` M-15 (second of
  three fixes that finding names).
  <br>Bit-identical to `gemm_w8a8_tiled` by the same argument as CUDA's kernel: the accumulator
  is int32 and integer addition is associative, so re-chunking K into words/steps cannot change
  the sum, regardless of grouping. New `TestMetal_gemmW8A8Reg` mirrors
  `cuda_vit_w8a8reg_test.go`'s structure exactly: routing correctness across 8 aligned/misaligned
  shapes (the kernel has no bounds checks, so a routing bug is out-of-bounds device access), then
  bit-exact equality vs `gemm_w8a8_tiled` on 6 shapes including the real so400m MLP shape
  `{100, 4304, 1152}` (both edges ragged). Verified with a deliberate TDD check: temporarily
  removing the sign-extension from `dp4a_manual` (an `& 0xFF` unsigned unpack instead of the
  arithmetic-shift sign-extending one) made the test fail immediately with a large numeric
  mismatch; restored, green. `go test -tags metal -race ./gpu/...` green (34 tests, including the
  whole-tower `TestVisionMetal_parityWithCPU`/`TestQwenMetal_parityWithCPU` at unchanged cosine
  1.000000000 — confirming the new kernel is bit-identical in production use, not just in the
  synthetic unit test), `go vet -tags metal`, `gofmt`, and staticcheck all clean across the root
  `gpu` module and both `qwenmetal`/`visionmetal` submodules.

- **`gpu.attention_tiled`: query-tiled, online-softmax attention for Metal (audit
  M-15's third and last fix) — built and verified standalone, deliberately NOT wired into any
  production forward.** The existing `attention` kernel re-reads the FULL K and V arrays from
  device memory once PER QUERY (one threadgroup per (head,query)) — ≈4.2 TB/image at SigLIP
  so400m's np=4096. A naive query tile still needs an `AT_QTILE×np` score matrix resident, which
  is why `attention` is one threadgroup per query in the first place and does not fit threadgroup
  memory at ViT patch counts — the only way past that is an ONLINE (flash-attention-style)
  softmax: process K/V in `AT_KTILE`-sized chunks, keeping a running max/sum/weighted-V
  accumulator per query, rescaling by `exp(old_max-new_max)` whenever a chunk raises the max. This
  RE-ASSOCIATES the softmax sum — mathematically the same result, not bit-identical to the
  untiled kernel's single-pass reduction. `AT_QTILE`(32) queries share one threadgroup, each on
  its own thread, running its own recurrence serially over `hd`; `AT_KTILE`(16)/`AT_MAXHD`(128,
  mirroring CUDA's own `ATTN_KTILE`/`ATTN_MAXHD` staging-kernel constants) bound the static K/V
  staging arrays (16 KiB total, comfortably under budget) — a tower with `hd > AT_MAXHD` cannot
  use this kernel; `AttentionTiledEligible`/`AttentionTiledDispatch` are the Go-side contract
  callers must check before dispatching.
  <br>**Deliberately not wired into `gpu/visionmetal` or `gpu/qwenmetal`'s production `attn` call.**
  The audit finding's own Fix text calls out "re-baseline the ViT parity gate" as an explicit,
  separate step — wiring this in changes the whole tower's parity-gate baseline, which needs its
  own measurement pass on real hardware and shapes, not a decision folded into the kernel landing
  silently. Found via goinfer's `docs/audit-metal-2026-09-12.md` M-15.
  <br>New `TestMetal_vitAttentionTiled` (float64 CPU reference, shapes chosen to exercise both the
  ragged last query-tile and the ragged last K-chunk, plus `hd == AT_MAXHD` exactly): measured
  worst Δ 5.36e-07 — tighter than the untiled kernel's own stated 5e-5 bound despite the extra
  re-association, at these shapes; gated at 1e-4 (2x the untiled bound) for real margin on a
  different draw. `TestMetal_vitAttentionTiled_matchesUntiled` compares directly against
  production `attention` on identical inputs (both on Metal): worst Δ 4.47e-07. Verified with a
  deliberate TDD check: removing the running-accumulator rescale (the classic flash-attention
  ordering bug — updating the sum/max before rescaling the OLD accumulator instead of after) made
  the test fail immediately at Δ 0.735; restored, green. `go test -tags metal -race ./gpu/...`
  green (37 tests), `go vet -tags metal`, `gofmt`, and staticcheck all clean.

### Added

- **`gpu.Device.CurrentAllocatedSize()`: the device's actual native GPU-side allocation, in
  bytes.** Added so a leak test can assert on real freed memory instead of this package's own
  ledger. `Device.LedgerLen()` counts entries in `allocs`/`objs`, which `ReleaseAll`/
  `ReleaseObjects` clear unconditionally *before* sending `release` to each id — a leak test
  asserting only `LedgerLen()==0` after `Close` cannot distinguish "every buffer was actually
  released" from "the release loop silently did nothing," since both leave the Go-side slice
  empty. `CurrentAllocatedSize` reads `MTLDevice.currentAllocatedSize` directly, independent of
  this package's own tracking and immune to macOS's page compression (unlike RSS). Found via
  goinfer's `docs/audit-metal-2026-09-12.md` G-06. Verified with a deliberate TDD check: with
  `ReleaseAll`'s release loop temporarily removed to simulate a real leak, the existing
  `TestLedger_buffers` (asserting `LedgerLen()==0`) still passed — confirming it cannot catch this
  class of bug — while the new `TestCurrentAllocatedSize_reflectsRealAllocation` correctly failed;
  restored, both green. `go test -tags metal ./gpu/...` green (34 pass / 0 fail / 3 skip), `go vet
  -tags metal ./gpu/...` and `gofmt` clean.

### Changed

- **`embed`'s GGUF dequant kernels: branchless IQ2_S/IQ3_S sign handling, a real bounds-check
  fix for Q4_K/Q5_K/Q2_K/Q3_K.** IQ2_S/IQ3_S now XOR the sign bit into the float32 bits instead
  of branching — `iq2sGrid`/`iq3sGrid` are documented sign-free magnitudes, so the product is
  always ≥0 and this is IEEE-754-exact negation, bit-identical to the branchy form. IQ3_S was
  also restructured from a flat 256-iteration loop into sub/gridChunk/i nesting, removing
  redundant per-element recomputation (`db` 8× more often than needed, the grid index 4× more).
  Separately, Q4_K/Q5_K/Q2_K/Q3_K replaced an accumulated output-index counter with direct index
  arithmetic plus reslicing `dst` to a constant length/cap — confirmed via
  `-gcflags="-d=ssa/check_bce/debug=1"` that this eliminates the one hot-loop bounds check the
  counter form defeated (Go's prove pass cannot bound an arbitrary running counter against
  `len(dst)`, but can bound a direct `j*64+l`-style index once `len(dst)` is a literal constant).
  Bit-identical to the pre-change kernels (compared as bits, not values, across ragged K and the
  zero-scale path); `TestIQDequant_matchesReference` (real llama.cpp reference data) and the full
  `embed` suite unchanged. Measured (Apple M1 Pro, `benchstat` n=5): IQ2_S −58%, IQ3_S −63%,
  Q5_K −19%, Q3_K −12%, Q4_K −9%, Q2_K −7%.

- **`linalg.MatmulBT`/`MatmulBTInto`: K=1024 now routes through the large-K cache-conflict pack
  path, below `packKThreshold`(2048).** A fine-grained sweep of K=768..4096 found the packing win
  isn't a function of raw K size — it's whether K's pack tile is itself an exact power of two
  (which is what makes the anti-conflict stride pad, `packStridePad`, fire at all). K=1024 and
  K=2048 (both pure multiples of 1024) show the strongest wins; K values that decompose into one
  1024-tile plus an awkward remainder (1152..1920) stayed flat to modest even after trying to give
  that remainder its own simpler code path — so this ships as a single named exception, not a
  lowered threshold. Confirmed shape-robust (M=8..256, N=768/1024/3072, all `p=0.008`) and against
  the real public entry point directly (`MatmulBTInto`, stashed/unstashed for a clean before/after):
  −31.15% (`p=0.008`, `n=5`), matching the internal harness almost exactly. Lands on three real,
  shipped, parity-gated encoder families whose `hidden_size` is exactly 1024 — their QKV/output/
  FFN-in projections all use K=hidden: `BAAI/bge-large-en-v1.5`, `BAAI/bge-m3`,
  `mixedbread-ai/mxbai-embed-large-v1`. K=1024 is not bit-identical to the unpacked path the way
  K%768==0 cases are (the pack tile width, 1024, differs from the unpacked path's 768, so the two
  accumulate K in a different grouping) — worst observed delta ~5.5e-5, well inside the encoder's
  own whole-forward parity bar (5e-3 abs / 0.9999 cosine, `encoder/coverage_bert_test.go`). Also
  corrected this file's own pre-existing comment, which overclaimed unconditional bit-identity for
  every packed case — already false for K=2048/4096 (both in production, neither K%768==0), simply
  never checked because both clear the real tolerance-based gate regardless.

## [1.42.0] — 2026-09-12

### Fixed

- **`linalg.parallelSpawnCols`: revert the `sync.WaitGroup.Go` (Go 1.25) migration — it costs a
  real allocation, caught by CI going red on this release's own prep commit.** `d295ba5` ("go fix:
  modernize loop and concurrency idioms") replaced the manual `wg.Add(1); go func(){ defer
  wg.Done(); ... }()` with `wg.Go(func(){ ... })`, described as mechanical/no-semantic-change and
  verified only by `go build`/`go vet`/`go test` — none of which catch an allocation-count
  regression. `stdlib`'s `WaitGroup.Go` wraps the caller's closure in its own internal
  `go func(){ defer wg.Done(); f() }()`, and under `-race` that wrapper costs one additional heap
  allocation per call to `parallelSpawnCols` (not per worker spawned — confirmed by direct
  measurement, not assumed: `TestMatmulBTQ8Into_parallelScratchPooled`'s `AllocsPerRun` went from
  7.0 to 8.0, workers held fixed, on both `nvidia-rtx2070s` (linux/amd64) and CI's linux/arm64
  runner). Reverted to the manual pattern; confirmed on `nvidia-rtx2070s` (real hardware, not
  QEMU): the original `wg.Go` code fails `TestMatmulBTQ8Into_parallelScratchPooled` deterministically
  (3/3 runs) at `GOMAXPROCS=4` under `-race`, the revert passes deterministically (3/3 runs) under
  the same conditions; full `go test ./linalg/... -race` green after the revert (128 PASS / 9 SKIP
  / 0 FAIL). Caught before the tag, not after: CI went red on both the `d295ba5` push and this
  release's own prep-commit push, which is what sent this investigation looking for the cause
  rather than re-running the gate until it happened to go green.

### Added

- **`linalg`: split-half int4 now serves M>1 — a split-half-only `WeightMat` can serve prefill,
  not just decode (audit M-22 follow-up, prerequisite for
  goinfer's `docs/task-int4-layout-2026-09.md` L5).** `RepackInt4SplitHalfInPlace`/
  `WrapInt4SplitHalfOnly` (v1.41.0) shipped M=1-only: `WeightMat.MatmulBTW4A8Into` panicked at
  M>1 for a split-half-only tensor by design, since there was neither a canonical fallback nor a
  split-half kernel above M=1. Not a per-row loop over the M=1 kernel — that would re-pay the
  nibble unpack per activation row, the exact cost the S-01 tile mechanism exists to remove, and
  would make prefill through this layout slower than canonical. New: `dotW4A8SplitHalfTile4RowAVX2`
  (`dot_w4a8_splithalf_tile_amd64.s`), a split-half-input variant of the S-01b AVX2 tile —
  identical register blocking and accumulation order to the canonical tile
  (`dotW4A8Tile4RowAVX2`), only the nibble-unpack prologue changed to split-half's (no
  `VPUNPCKLBW`/`VPUNPCKHBW`, the same two-instruction deletion `dotW4A8SplitHalfAVX2` already
  makes over the canonical M=1 kernel). Bit-identical to the canonical tile by construction.
  <br>`WeightMat.MatmulBTW4A8Into` dispatch by M: M=1 → the existing decode kernel; M≥4's
  `M&^3` tile-eligible rows → the new tile; the `M%4` remainder (all of M when 2≤M<4) → the
  same per-row kernel M=1 uses, fed from the batch's already-quantized activations. K%32==0
  stays a hard guard at every M — no ragged-tail path, matching the M=1 kernel's own contract.
  The M>1 panic is now unreachable for a successfully-constructed split-half-only `WeightMat`;
  it remains for a hand-built one bypassing the constructors' validation.
  <br>`W4A8Op` (`MatmulBTW4A8Batch`, the batched q‖k‖v / gate‖up path) gains a `SplitHalf []byte`
  field, routed at M=1 through the same kernel with no quad-alignment carve-out (unlike `Row4`,
  split-half doesn't interleave rows — a `SplitHalf` op serves its whole requested range or none
  of it). The batch path still has no tile for either repacked layout, so a `SplitHalf` op at
  M>1 still panics — the message now names split-half too. Not reachable today: goinfer's two
  batch callers are both M=1.
  <br>Additive throughout: canonical-only, "both", and row4 dispatch are all byte-for-byte
  unchanged.
  <br>Verified on real AVX2 hardware via a linux/amd64 container under QEMU (docker/OrbStack
  `--platform linux/amd64`, TCG emulates AVX2) — checked, not assumed: Rosetta on this Mac
  (macOS 26.6.2) does NOT expose AVX2 to a darwin/amd64 binary, confirmed by running
  `TestAVX2_detection` under it first. `go build`/`go vet` clean on amd64 (QEMU) and arm64
  (native); every new test — bit-identity of the tile against canonical
  (`TestMatmulBTW4A8SplitHalfTile_bitIdenticalToCanonical`, M∈{4,5,7,8,16,64}, K∈{1536,2048,
  4096,8960}, N incl. one not a multiple of 8), the M=1-alone-vs-inside-a-batch M-consistency
  diagonal (`TestWeightMatW4A8_MConsistentAcrossSplitHalfDispatch`), the repacked-only path
  extended to M>1 (`TestWeightMatSplitHalf_repackedOnlyMatchesCanonical`, M∈{1,2,3,4,8,64}), and
  the batch path both matching canonical at M=1 and panicking (named) at M>1 — asserts the tile
  actually engaged (`w4a8SplitHalfTileRows`'s own returned row count, not merely `hasAVX2`) before
  trusting a result, so a silent fallback could not pass unnoticed. Full `go test ./linalg/...`
  green on amd64 (QEMU) and arm64 (native), `-race` clean on both; one unrelated pre-existing
  test, `TestFMAPeakAMD64_empirical`, fails under QEMU (it infers a clock speed from measured
  GFLOPS, and TCG emulation runs nowhere near real clock rates) — not a regression, not gated by
  this change, excluded from the run with `-skip`.
  <br>**Acceptance bar, pre-registered before nobara measures it.** The tile exists so a
  split-half-only tensor can serve M>1 without falling behind canonical, not to speed prefill up.
  In a 4-row tile the nibble unpack is already amortized over four activation rows, so the two
  VPUNPCK per group the M=1 kernel deletes are worth roughly a quarter as much per MAC here;
  expect the tile within a few percent of the canonical tile, possibly inside the spread. Bar: at
  M≥4, not slower than the canonical tile beyond the run's spread; at M=1, the existing +2.1%
  decode at zero extra RSS (goinfer L5's measurement, on the same box).
  <br>**Acceptance bar: measured, clears.** On `nvidia-rtx2070s` (nobara-pc, AMD Ryzen 7 3700X),
  `BenchmarkMatmulBTW4A8Canonical` vs `BenchmarkMatmulBTW4A8SplitHalfTile` (3 runs each,
  `-benchtime=500ms`, median): M1 14.9→17.1 GMAC/s, M4 25.7→27.3 GMAC/s, M8 67.4→69.8 GMAC/s,
  M32 98.3→88.4 GMAC/s (inside canonical's own 83–110 run-to-run spread at this shape, not a
  regression), M128 179.4→186.9 GMAC/s. The tile is at parity or faster than canonical at every
  M≥4 measured, clearing the pre-registered bar.

`perfgate` VERDICT: PASS — no regression vs v1.41.0 above each shape's floor — 9/42 shapes
resolve the 5.0% class (unsurprising: this release's benchmark, `BenchmarkMatmulBTW4A8SplitHalfTile`,
is new in this section and has no v1.41.0 baseline to compare against — reported as new, not
judged; every shape perfgate could compare — the unchanged canonical/row4/batch dispatch paths —
came back flat). Measured on `nvidia-rtx2070s` (nobara-pc) at `34f7790`, the tree including the
`parallelSpawnCols` revert above.

`vulncheck` STATEMENT: no reachable vulnerabilities in 15/15 modules at 34f7790, nobara-pc,
2026-09-12.

## [1.41.0] — 2026-09-11

### Fixed

- **`gpu/anncuda`: OOM at `NewI8Index`/`ScoreBatch`/`TopKBatch` now releases whatever had already
  landed on the device instead of leaking it (audit C-04, the anncuda half).** C-04 (v1.40.0)
  fixed this for `annmetal` and noted the CUDA backend still had the older pattern — recover
  registered before the allocations with nothing by which to release them, or a release `defer`
  registered only after all of them succeeded — and left it as future work needing a CUDA box to
  verify. All three sites now declare their buffers before a single `defer` that releases
  whatever succeeded and converts the panic to an error, mirroring `annmetal` exactly.
  Also found while porting the fix: `growBuf` (the scratch-reuse helper `TopKBatch`'s small-batch
  path shares across calls) released the old buffer before allocating the new one, so a panic out
  of the allocation left the caller's field pointing at an already-released buffer rather than its
  old, still-valid one — a later call on the same index would reuse a freed handle. Reordered to
  allocate first. Verified on `nvidia-rtx2070s` (nobara-pc): full `gpu/anncuda` suite green under
  `-race`, including `TestCUDATopK_scratchReuseIsInert`, which exercises the `growBuf` path
  directly across 8 calls with varying (M, k). The OOM panic path itself still needs a real device
  failure to reach and is not claimed as tested (same shape as G-07).

- **`ann.HNSW` int8-mode neighbour scoring now batches through the new `linalg.DotI8x8` —
  1.42x on `nvidia-rtx2070s`, confirmed end to end (audit M-21).** `scoreInto`'s f32 mode has
  batched 8 candidates per call since item 15; int8 mode stayed one `DotI8` call at a time because
  no gathered 8-row int8 kernel existed. `DotI8x8` is the AVX2 kernel recovered from `c888546`
  (deleted as dead code when the GEMM it was built for reverted — a linear B-matrix scan lost to
  the prefetcher once B stopped fitting cache; HNSW's candidate set has no sequential prefetch to
  lose in the first place, since `h.code(ids[i])` is already an arbitrary gather regardless of
  kernel shape, so that retirement reason doesn't carry over). Bit-identical to eight separate
  `DotI8` calls — integer arithmetic is associative, no overflow risk for any length this library
  sees — gated by `TestHNSW_int8BatchedScoringMatchesPristine`, asserted EXACT rather than to a
  tolerance.
  <br>Wiring this in surfaced a second, independent bug, caught only because the first measurement
  came back flat: `scoreInto`'s entry guard was `h.scoreUnbatched || len(h.vecs) == 0`, and int8
  mode never populates `h.vecs` (`Add` stores int8 data in `h.bq` instead) — so that guard was
  unconditionally true for every int8-mode index, silently forcing the scalar per-candidate path
  regardless of `h.scoreUnbatched`, for as long as this branch has existed. The correctness gate
  couldn't catch it because the bypassed path computes the same right answer. Caught by chasing an
  unexpectedly flat benchmark through three levels of isolation (kernel-only, then real-corpus
  scoreInto, then a rigorously interleaved A/B) until the mismatch between "the kernel is provably
  faster in isolation" and "the integration measures flat" had nowhere left to hide. Full chase,
  including the two dead ends it passed through first (a wrong memory-latency diagnosis and a
  verified-but-useless prefetch attempt) recorded in `perf-dead-ends.md` §8.13.

### Added

- **`linalg.WeightMat` int4 tensors can now be built repacked-only — no resident canonical
  nibbles/scales at all, closing the 2x-memory gap audit M-22 found (aikit side; the loader that
  would actually call this on a real checkpoint is goinfer's, not this repo's, so that half stays
  a documented follow-up — see the M-22 entry in `docs/audit-2026-09-10.md`).** Additive: every
  existing constructor, method, and caller keeps its exact current behavior and dispatch order —
  `WrapInt4`/`RepackInt4Row4`/`RepackInt4SplitHalf`-built ("canonical" and "both") WeightMats are
  untouched, checked by `TestWeightMatInt4_existingPoliciesUnchanged`.
  <br>New API: `RepackInt4Row4InPlace`/`RepackInt4SplitHalfInPlace` (permute the caller's OWN
  q4/q4s bytes into row4/split-half order in place, consuming the input — peak extra memory is
  ONE quad's or row's worth of scratch, not a second tensor-sized array, because both layouts are
  fixed permutations local to one quad/row); `RepackInt4Row4Quad`/`RepackInt4Row4ScalesQuad` and
  `RepackInt4SplitHalfRow` (the same per-quad/per-row transform, exported so a loader streaming
  bytes off an mmap'd checkpoint can write repacked order directly into a fresh destination
  buffer — canonical never touches the heap at all); `WrapInt4Row4Only`/`WrapInt4SplitHalfOnly`
  (wrap already-repacked bytes, e.g. pre-repacked on disk); `Int4Row4Usable`/`Int4SplitHalfUsable`
  (gates a caller checks before committing — there is no canonical fallback once repacked-only);
  `IsInt4()` (int4-resident in ANY layout) and `Int4Layout()` (which one). `Int4()` KEEPS its
  narrow pre-existing meaning — ok iff canonical bytes are present, not iff the tensor is int4 —
  because a GPU consult and other canonical-bytes-only callers key off it; `IsInt4()` is the new,
  separate "is this tensor int4 at all" question. No `DropCanonical()`: a mutable drop-after-the-
  fact was considered and rejected during design (would need a goinfer-side dispatch fix too,
  since goinfer routes W4A8 off `Int4()`'s ok flag) in favor of committing to a layout once, at
  construction.
  <br>`Row()` is layout-independent (works identically on canonical, row4, split-half, or
  repacked-only, bit-identical to `DequantizeRowInt4` — `TestWeightMatRow_repackedMatchesCanonical`
  across `{4,1536} .. {128,8960}`), which is what lets a tied embedding table (read per-token via
  `Row()` *and* driven through the matmul as the LM head — goinfer's largest tensor) be
  repacked-only. `MatmulBT`/`MatmulBTInto` gained one new dispatch case for `q4Row4`/`q4SplitHalf`
  present without canonical; the existing `q4 != nil` case is byte-for-byte unchanged and checked
  first. `MatmulBTW4A8Batch`'s upfront shape validation and `w4a8BatchOp`'s edge fallback now
  substitute Row4's length/bytes for canonical's when `W4` is nil (row4 is documented to be the
  same byte count as canonical for the same N), and panic with a clear message instead of a nil-
  slice fault on a genuinely unaligned edge a repacked-only op can't serve.
  <br>Verified on both arches (`nvidia-rtx2070s` for amd64/split-half): `go build`/`go vet`/
  `go test -v`/`go test -race` all green on arm64 (apple-m1pro) and amd64; in-place-vs-out-of-
  place and streamed-vs-in-place byte-for-byte equality; a gate-failure (rows not a multiple of 4)
  leaves the input completely untouched; `testing.AllocsPerRun` confirms allocation count is
  independent of row count — 2 allocations on arm64 (nibble scratch + scale scratch), 1 on amd64
  (split-half doesn't repack scales, only nibbles). No batch-path equivalent exists for
  split-half — it's M=1-only with no `W4A8Op`-style batch struct, so there was nothing there to
  fix.

`perfgate` VERDICT: PASS — no regression vs v1.40.0 above each shape's floor — 33/45 shapes resolve
the 5.0% class (unsurprising: M-22 adds new dispatch branches reachable only from the new
repacked-only constructors, never on the existing canonical/"both" paths this gate measures).

`vulncheck` STATEMENT: no reachable vulnerabilities in 15/15 modules at nobara-pc, 2026-09-11.

## [1.40.0] — 2026-09-10

> **PERFGATE EXCEPTION: `go run -C tools ./perfgate v1.39.1` returns `VERDICT: FAIL`, and it is a
> false positive from perfgate's own baseline-comparison model — not a production regression.**
>
> Darwin/arm64, apple-m1pro, 2026-09-11T05:33:22Z: 5 regressions, reproduced on perfgate's own
> second measurement — `GEMV_W8A8_baseline` and `W8A8SpanShapes` at K768/N200000, K3584/N18944,
> and K4096/N4096, all +126% to +235%. Every regressed shape clears the 16.78M-MAC parallel
> threshold; every shape under it is flat. That pattern looks like a dispatch regression and
> is not one.
>
> The cause is this release's own G-08 fix (`d3cd792`), landing on the near side of the exact
> comparison that would expose it. Before G-08, `GEMV_W8A8_baseline` and `W8A8SpanShapes` left
> the Workspace threshold at its default, so a shape above 16.78M MACs silently fanned out across
> all 8 cores — which is what G-08 flagged (`K4096_N4096` inflating a recorded "45x" kernel
> comparison by the worker count, docs/audit-2026-09-10.md §G-08). The fix pins
> `ws.SetThreshold(math.MaxInt)` in both benchmarks so every shape now measures the SERIAL kernel
> only, by design. perfgate then compares HEAD's binary (serial, pinned) against v1.39.1's
> (unpinned, parallel at these shapes) under the same shape name: same kernel, fewer cores, not a
> slower kernel.
>
> Verified three ways, not just argued: (1) `w8a8Span` / `w8a8SpanRows` / `dotI8` /
> `MatmulBTW8A8Pre` are byte-identical between v1.39.1 and HEAD — `git diff v1.39.1 HEAD --
> linalg/quant.go` touches none of them, only the batched-M-01 and quantiser-M-03 call sites; (2)
> prev/cur test binaries built once and run interleaved 4x apiece at K768/N200000 land at 1.58ms
> / 5.15ms with <1% spread on each side — deterministic, not thermal drift (an earlier
> git-bisect pass using single-sample, non-interleaved timing did chase a false lead into a
> go.mod-only commit before this was caught); (3) removing the `SetThreshold` pin from HEAD's
> `W8A8SpanShapes` and rerunning K768/N200000 recovers 1.43-1.50ms, matching v1.39.1 — the
> production dispatch path, unpinned, is unaffected by anything in this release.
>
> No code on this path changed this release; only the benchmark's definition of what it measures
> did, and only once. v1.41.0's A/B will compare two serial-pinned binaries and see none of this.
> Recorded as an exception rather than reset so the next perfgate run against v1.40.0 is trusted
> at face value.

Remediation of the whole-repo performance audit (`docs/audit-2026-09-10.md`): every
actionable correctness finding, 21 of 24 major performance findings, and the gate
hardening that makes the rest of it hold. Highlights, all measured and all with the
box named in their entry:

- **CUDA ViT int8 GEMM 13.8-14.0x** — from the roofline campaign's 7% of `dp4a` roof to
  essentially at it (M-12).
- **encoder end-to-end -31.4%** on a long forward (800.1ms -> 549.0ms), from routing the
  activations to the hand-written SIMD kernels that had no callers (M-07) and fanning the
  attention head loop (M-05).
- **amd64 acc64 attention AV 4.8x**, arm64 canonical W4A8 tile **1.93x**, amd64 int8-weight
  GEMM **2.07x**, batched W8A8 prefill **2.9-4.2x** on arm64 — four new hand-written kernels
  and one dispatch fix.
- **`FlatI8.QueryBatch` 3.6x** and **`late.MaxSim` 2.4x** on the retrieval side.
- **six correctness fixes**, including a CUDA write-after-read race on the ViT segment bounds
  and a Metal command-buffer abort that was silently returning the previous layer's output.
- **`perfgate` can now fail**: coverage from 6 measured rows to 45, a blind run exits non-zero,
  a FAIL must reproduce, and `releasegate` requires the VERDICT in this file.

### Corrected

Two claims in earlier entries were wrong and are corrected here rather than by rewriting a
shipped release's text:

- **`ann.FlatI8.QueryBatch` never had "work-stealing goroutine dispatch"** (v1.28.0's
  `bm25.Index.TopKBatch` entry says the new batch APIs mirror it). It was a serial `Query` loop
  until audit M-18 in this release routed it through the batched M-row GEMM — which is a
  batched kernel, not work stealing.
- **`docs/task-simd-audit.md`'s "every W8A8 caller at M>=4 gets the tile"** was not true of
  `MatmulBTW8A8Batch`, which carried its own per-pair loop. Audit M-01 in this release makes it
  true.


### Fixed

**`gpu/anncuda.TopKBatch` batches its uploads and caches its top-k partials — 15.3% (audit
M-17).** The small-batch path did four separate synchronous host→device transfers (two `SetU32`
round-trips plus two `Upload`s, each of which synchronizes on both sides since this release's
C-01 fix), and `launchTopK` allocated AND FREED its `partIdx`/`partVal`/`pBuf` on every call —
on the path whose entire problem is per-call fixed cost. The `topkScratch` struct already had
`pIdx`/`pVal`/`pBuf` fields for exactly this and nothing used them. Now: one `UploadBatch` for
all four transfers, and cached partials for batches at or below the scratch width (wide batches
still allocate per call, so a one-off cannot pin them for the process's life — the same rule the
score matrix follows).

Measured on `nvidia-rtx2070s`, dim 256 k=10: N=200k/M=1 **-21.3%**, M=4 -16.1%, M=8 -17.3%;
N=500k/M=1 -12.3%, M=4 -13.2%, M=8 -11.2%; geomean **-15.3%** (all p=0.002). The audit put the
avoidable round-trips at "roughly half" of the 0.409 ms single-query path; measured it is 15-21%,
so that estimate was high — recorded as measured rather than as predicted. `BenchmarkTopKBatch`
is new; this module had no benchmark, which is why the figure was counted from the call sequence.


**`gpu/enccuda` stages small transfers through pinned memory on the queue's stream — up to 30.5%
(audit M-15).** The matmul path called blocking `gpu.Upload` twice from PAGEABLE memory, then
`Sync`, then a blocking `Download` — and since this release's C-01 fix each `Upload` also
synchronizes on BOTH sides, so a call carried four device-wide syncs for its transfers alone,
while this module's own pinned/async primitives (`NewHostBuffer`, `UploadAsync`, `ReadToHost`)
went unused. Operands are now memcpy'd into pinned host buffers and uploaded with `UploadAsync`
on the queue's own stream: stream order means the kernel launched next observes the bytes with
no host wait, so those syncs disappear and the call keeps the ONE sync it already had before
readback. Measured on `nvidia-rtx2070s`: **-30.5%** (M128 K64 N128), -29.3% (M80 K64 N80),
-16.7% (M64 K384 N384), -14.8% (M80 K384 N384).

GATED ON STAGED BYTES, and the gate is a measured correction rather than caution: `UploadAsync`
requires a pinned source, so the operands must be copied into pinned memory first, and above
~1 MiB that copy costs more than the syncs it saves. A first version had no gate and regressed
the largest shape **+11.4%** (M128 K768 N768, 3.1 MB staged). Payloads over 1 MiB keep the
blocking path; that shape now measures flat, and M512 K768 N3072 is unchanged.


**Metal ViT forward batches a layer into ONE command buffer, and quantises the shared activation
once — 38.5% at the small tower (audit M-13).** Every op was its own `Queue.Run1D`/`Run2D`:
commit, wait, drain a pool — about 24 per layer, roughly 290 per forward. Q/K/V additionally
re-quantised the SAME normed activation three times, because `proj` owned its quantise step.
`ForwardPatches` now opens one `gpu.Encoder` per layer and appends every dispatch to it, so a
forward costs **14** command buffers instead of ~290, and the shared activation is quantised
once and bound three times (6 `QuantRows` dispatches per layer become 4).

Measured on `apple-m1pro`: hidden=512/np=196 **169.6ms -> 104.2ms (-38.5%)**, hidden=768/np=576
880.0 -> 808.6 (-8.1%). The gradient is the mechanism — a fixed per-commit cost amortizes as the
ops get bigger — and it is why the small tower gains most.

Two pieces of infrastructure the audit named as blockers: `gpu.Encoder` gained `Dispatch2D` (the
tiled-GEMM shape, which the 1-D `Dispatch` cannot express — note it takes THREADGROUP counts,
like `Queue.Run2D`, not thread counts), and `visionmetal` replaced its three SHARED scalar slots
with a per-dispatch ring. The shared slots were only ever safe because each `Run1D` committed
AND WAITED, so a scalar was consumed before the next write; inside one command buffer nothing
waits between dispatches and every dispatch would have seen the last value written. The ring
panics rather than wrapping if a buffer exceeds it, because silently reusing a slot feeds one
dispatch another's argument — a wrong answer, not a crash.

Bit-identical, checked rather than argued: the GPU≡CPU parity delta is **8.34e-07 before and
after**, and `TestVisionMetal_repeatable` still reports four forwards on reused scratch as
bit-identical. As with M-16, this does not flip the crossover — Metal is still slower than the
CPU tower here (0.46x and 0.33x), it is just less slow.


**CUDA ViT attention stages K and Q through shared memory — 32-37% at real tower shapes
(audit M-14, CUDA half).** The score loop had thread `j` walking `k + j*hidden + off`, so
adjacent lanes read addresses `hidden` floats apart: every lane of a warp touched a different
cache line and used `hd` of the 32 floats it pulled in. K is now staged a `KTILE`-row tile at a
time with contiguous cooperative loads, and the query vector — which every thread in the block
reads identically — is staged once and broadcast from shared. Measured on `nvidia-rtx2070s`:
so400m/np729 **-31.9%**, so400m/np1024 **-34.1%**, qwen/np1024 **-36.8%**.

Bit-identical: each dot still accumulates d ASCENDING over the same values, and the softmax
max/sum reduction trees — whose width this file documents as a bit-identity dependency rather
than a tuning knob — are untouched. Only where the operands are read from moves.

Staging is DECLINED above a shared-memory budget, because it stops paying there and a first
version regressed: the score row is dynamic shared of np*4 bytes, so at large np the extra 8 KB
tile costs a block of occupancy per SM. Measured staged-vs-unstaged across np: -31.4% at 729,
-30.0% at 2048, **-9.0% at 3072, +11.1% at 4096** — it inverts. The gate is expressed in bytes
rather than patches, since the mechanism is the shared budget; np=4096 now measures -0.5%
(neutral, staging declined) instead of +11%.

`BenchmarkCUDAAttention` is new — this kernel had no benchmark, which is why the finding sat
unmeasured. NOT DONE: the Metal half (`gpu/metal_vit.go`) and the query-tiling the audit
actually asks for. Full query tiling needs QTILE x np scores resident, which does not fit
shared memory at these np — that is why the kernel is one block per query in the first place,
and getting past it means an online/flash-style softmax, which re-associates the sum and is a
numerics decision rather than a refactor.


**`gpu/annmetal`'s batched score GEMM gets the SIMD-group-per-row QTILE shape — 2.0x at skinny
M, and the dead end it retests does NOT overturn (audit M-16).** The batch path ran the 16x16
byte-tiled kernel: one output per thread, byte-granular threadgroup staging — the same shape
CUDA's own sweep ranked WORST, and the shape the July dead end measured when it recorded "the
GPU batch GEMM loses ~5x to the SIMD CPU". New `gemm_w8a8_qtile` uses the geometry `gemv_w8a8`
next door already proved: one SIMD-group per corpus row, its lanes walking the row in `char4`
chunks, with QTILE=8 accumulators so the corpus row is read ONCE and amortized across eight
queries. Bit-identical (int32 accumulator, same epilogue); `TestMetalGEMM_batchParityWithCPU`
reports worst score Δ **0.000e+00**.

Measured on `apple-m1pro`, dim 256: N=500k/M=8 54.2 -> **110.6 GMAC/s** (2.04x), N=100k/M=8
51.0 -> 99.9 (1.96x), and essentially flat at M=32/64 (110 -> 114) where the 16x16 tiles are
already well filled. So the tiled kernel WAS the wrong geometry at the skinny-M shape ANN
actually runs, which is the part of the dead end's premise the audit questioned — and it was
worth 2x.

BUT THE DEAD END'S CONCLUSION STANDS, and it is worth saying plainly rather than leaving the
2x to imply otherwise: at N=100k/M=64 the CPU path does **176.6 GMAC/s** against this kernel's
**112.1** — the CPU is still **1.57x faster**, and by MORE than before, because M-18 in this
same release made the CPU batch path 3.6x quicker. Both kernels also sit around 14 GB/s of
corpus traffic against the M1 Pro's ~200 GB/s, so neither is near roof; QTILE=8 means the corpus
is re-read ceil(M/8) times, which is the next lever. `BenchmarkMetalGEMMKernels` compares the
two kernels directly so this is re-checkable rather than re-litigated.


**CUDA ViT int8 projections get a register-blocked GEMM — 13.8-14.0x, from 7% of roof to
essentially at it (audit M-12).** Every int8 projection in `visioncuda` and `qwencuda` ran
`gemm_w8a8_tiled`: one output per thread, byte-granular shared staging, 32 `ld.shared.u8` per 4
`dp4a`. That is LSU-bound rather than MAC-bound, and it is the same kernel shape the roofline
campaign measured at 360 GMAC/s against this card's 4876 GMAC/s `dp4a` roof and then RETIRED
from the ANN path — a retirement that never reached the ViT path.

New `gemm_w8a8_reg`, the int8 twin of `gemm_f32_reg`: packed-word shared staging (one
`ld.shared.u32` feeds a whole `dp4a` instead of four `ld.shared.u8` feeding a quarter of one)
and a 4x4 micro-tile per thread, so 32 shared loads feed 64 `dp4a` — 0.5 loads per `dp4a`
against the tiled kernel's 8. Measured on `nvidia-rtx2070s` (RTX 2070 SUPER): siglip_qkv/np4096
715 -> **9867 GFLOP/s** (13.8x), siglip_fc1/np4096 713 -> **9975** (14.0x), siglip_qkv/np1024
705 -> **8730** (12.4x). ~9975 GFLOP/s is ≈4990 GMAC/s, i.e. at the recorded `dp4a` roof.

Edge tiles stage ZEROS and skip their stores rather than bounds-checking the inner loop, so the
kernel needs only K%16==0 and accepts any M and N. That is not a detail: a first version
required M%64 and N%64 like the f32 kernel, and SigLIP-so400m's intermediate width of 4304 is a
multiple of 16 but not 64 — so the MLP projections, which are most of a ViT's work, silently
fell back to the old kernel. The benchmark showed it as a skipped row.

Bit-identical to `gemm_w8a8_tiled` (exact int32 accumulator, same `aScale[m]*bScale[n]` epilogue
order), verified directly rather than inferred: `TestCUDA_gemmW8A8Reg` checks routing — a
misaligned shape reaching an unchecked kernel is out-of-bounds device access — then compares
the two kernels element-for-element on aligned AND ragged shapes, and asserts the output is not
all zeros. That test matters because the ViT parity fixtures are hidden=32, far too small to
align, so they exercise the fallback and prove nothing about this kernel.

`BenchmarkGEMMW8A8` gained a third arm. It compared tiled only against the naive kernel nobody
runs, which is why it could not see this: tiled beats naive 9.5x and still sat at 7% of roof
(part of audit G-08).


**amd64 gets the AVX2 f64 acc64 attention kernels — AV 4.8x, QK 1.15x (audit M-11).** S-04's
arm64 half landed the NEON lane-per-output ports in v1.33.0; the amd64 half stayed pure Go, so
at depth 8k the f64 attention was the token on a 3700X. `avAcc64AVX32` folds a 32-dim V block
into 8 YMM f64 accumulators and `qkAcc64AVX4` computes four keys' dots one key per lane.
Measured on `nvidia-rtx2070s` (Ryzen 7 3700X), benchstat `-count=6`: **AV -78.9%/-79.1%/-79.2%**
at depth 130/2048/8192, **QK -9.7%/-13.3%/-12.5%**, geomean **-57.0%** (all p=0.002).

The split between the two is the audit's own diagnosis confirmed: the AV block kept its
accumulators in MEMORY and ran at ~40% of its bound, so it had the headroom; QK was already at
80% of its scalar issue bound and gains correspondingly little. QK's modest figure is also a
property of this port — a YMM holds four f64, and with one key per lane the four keys' dims must
be gathered a lane at a time (`VINSERTPS`), where arm64 does sixteen keys. A wider or
transposing form is the obvious follow-up.

Bit-identical to the Go reference, and the reason is worth stating because it is what permits
FMA at all: `acc += w * float64(v[d])` on amd64 is a separate multiply and add (Go does not fuse
below `GOAMD64=v3`) while `VFMADD231PD` rounds once — but both operands come from float32, so
the product needs at most 48 mantissa bits against float64's 53 and is EXACT. The rounding FMA
skips never happens. `TestMatmulAVAcc64_exactMatchesStrided` and
`TestMatmulQKAcc64_exactMatchesStrided` pass on amd64, plus three new tests: both kernels are
LOAD-BEARING (they engage rather than silently declining) and each is bit-exact against the Go
block it replaces.


**arm64 gets a 4-row W4A8 tile on the CANONICAL layout — 1.93x (audit M-02).** S-01 gave amd64 a
layout-free 4-row tile inside the canonical span (1.65-1.90x), but arm64's half of S-01 was
scoped to the ROW4 layout and reachable only through `WeightMat.MatmulBTW4A8Into`. Every caller
without a repacked tensor — paged MoE experts, any tensor that declined the repack (K%32, N%4),
`MatmulBTW4A8Batch` at M>1, and the uniform `WeightMat.MatmulBTInto` — kept running the M=1 GEMV
once per (row, column) pair. New NEON kernel `dotW4A8Tile4RowSDOT`: one weight group unpacked
ONCE (AND/USHR/ZIP1/ZIP2/SUB/SUB) and the group scale broadcast once, with four activation rows'
SDOT pairs run against them into four f32 accumulators.

Measured on `apple-m1pro`, benchstat `-count=8 -benchtime=2s`, K=1536 N=2048: M=4 **-61.2%**,
M=8 **-46.0%**, M=32 **-54.5%**, M=128 **-61.1%**, geomean **-48.1%** (1.93x, all p=0.000). M=1
— where the tile declines — moves +1.9%, below the harness floor.

Bit-identical to `dotW4A8FoldSDOT` by construction, which is the design constraint rather than a
nice property: each row runs the identical instruction sequence in the identical order, and
nothing is shared between rows except the unpacked weights and the scale broadcast, neither of
which enters a reduction. `TestMatmulBTW4A8_MConsistent` forbids the result depending on M and
goinfer's speculative verify relies on that. Three new tests pin it: the tile is LOAD-BEARING
(it engages and writes non-zero — a silently-declining kernel would leave every other test
passing against the old span), bit-exact against `dotW4A8FoldSDOT` at K values straddling the
group boundary, and the zero-activation-row shortcut is preserved.

Unlike amd64 this needs no VNNI-style exclusion: that one exists because `dotW4A8` prefers a
differently-folding VNNI kernel at M=1, so an AVX2-fold tile would make the result M-dependent.
arm64 has one canonical kernel and this reproduces it exactly.


**amd64 Q8 encoder no longer widens the whole int8 weight matrix to f32 on every matmul call —
2.07x (audit M-23).** The int8 weight path widened the entire `[N,K]` matrix into a pooled `deqW`
buffer per call — up to 9.4 MB written and read straight back, O(N*K) and INDEPENDENT of
sequence length, ~113M weights per forward per worker. arm64 has avoided this since item 22 by
widening inside the b-panel pack, but that form runs `Dot2x8`, which off arm64 is the scalar
fallback, so amd64 kept the dequant-then-GEMM path.

The amd64 form is `fusedQ8Strip`: widen ONE N-STRIP at a time (256 rows, ~3 MB — L2-resident
rather than DRAM) and run the ordinary `blockedFill` over it, which on amd64 is the
`blockRows3x4`/`Dot8x4` path the f32 GEMM already uses. No new kernel. Measured on
`nvidia-rtx2070s` (Ryzen 7 3700X), benchstat `-count=6`: L80 wqkv **-61.1%**, L80 fc11
**-62.7%**, L80 fc2 **-63.1%**, L80 outproj **-43.6%**, L512 fc11 **-12.6%**, geomean
**-51.7%** — the gradient across L is the mechanism, since the widen does not amortize with
sequence length.

Bit-identical, and by reuse rather than by argument: `fusedQ8Strip` calls `blockedFill` itself,
slices `dst` at the strip's first column while keeping `N` as the row stride, and sizes the
strip as a whole number of `nBlock` tiles — so the n/m/k tiling, and therefore the accumulation
order, is exactly the full-width call's. `TestMatmulBTQ8Fused_bitIdentical` passes on amd64
against `DequantizeRowsInt8Into + MatmulBTInto`, which is precisely the path amd64 took before,
so encoder output is unchanged bit-for-bit; its companion `TestMatmulBTQ8Fused_mutationDetected`
confirms that gate is not vacuous.

NOTE the audit prescribed a different fix — "the W8A8 path the arm64 build already takes". That
would have been wrong twice over: arm64 takes a fused WEIGHT-ONLY path, not W8A8, and W8A8
quantizes activations, which this file records as having fallen below the 0.97 reranker bar.
Taking it literally would have traded a correctness bar for speed.


**Matmul fan-out hands out work dynamically instead of one fixed shard per worker — 11.5%
(audit M-08).** `parallelSpawnCols` split the output columns into one equal shard per worker, so
the slowest-STARTING worker set the barrier for all of them. S-02 measured the mechanism on
decode — a goroutine start spread of 92.6 µs against a 57.7 µs median shard — and measured the
remedy at **1.135x at six workers**, recording it as "complementary rather than a substitute"
for the batch form that shipped in v1.34.0. It was then never built. Workers now pull 8-aligned
chunks from an atomic counter, so an early-woken worker absorbs a late one's share. Measured on
`apple-m1pro`, benchstat `-count=8 -benchtime=2s`, over the batched prefill shapes: geomean
**-11.5%**, and on the shapes that actually fan out -7.5% to **-21.7%** (all p=0.000) — in line
with the 1.135x S-02 predicted. The two serial-path shapes in the set move +1.6% and +0.6%,
below the measured harness floor and not attributable.

Numerically inert, for the same reason the fan-out WIDTH already was: every output column is
still computed in full by exactly one worker and chunks stay 8-aligned, so no 8-column group is
split and which worker takes a chunk never enters the arithmetic.
`TestParallelWidth_bitIdentical` and the M-consistency suites gate it, plus `-race`.


**`embed`: Q6_K dequant hoists the `d·scale` product out of its element loop (audit M-24).** The
sub-block index `is` takes only two values across the 32 iterations, so the same eight products
were recomputed sixteen times each — four float32 multiplies per output element, on a load-time
path that runs over every tensor in the file. Bit-identical, and the grouping is what makes it
so: the original reads `d * float32(scale) * float32(q)`, which Go evaluates left to right as
`(d*scale) * q`, so precomputing `d*scale` preserves the same two roundings in the same order.
`TestDequantQ6KBlock_hoistIsBitIdentical` compares BITS (not values) against the pre-hoist body
and was verified to fail on a 1-ULP perturbation.


**CPU-only `FlatI8.QueryBatch` uses the batched M-row GEMM — 3.6x (audit M-18).** The batched
W8A8 kernel was already in the file, reachable ONLY through the GPU shard split; with no device
attached `QueryBatch` fell through to a per-query loop, so the corpus weight matrix was streamed
once per query instead of once per batch. Every recorded GPU "x vs CPU" crossover was measured
against that non-batching baseline. Measured on `apple-m1pro`, benchstat `-count=6`, dim 256:
N=10k/batch=8 **-72.6%**, N=10k/batch=64 **-78.3%**, N=100k/batch=8 **-66.8%**,
N=100k/batch=64 **-70.3%**, geomean **-72.3%** (all p=0.002) — above the 2.1-2.5x the
shard-split records bounded it at. `BenchmarkFlatI8QueryBatchCPU` is new.


**`late.MaxSim` scores eight document tokens per kernel call — 2.4x (audit M-20).** Late
interaction is the one-vs-many shape `linalg.Dot8x4` exists for, but `MaxSim` was calling the
single-row `linalg.Dot` once per (query token x doc token) pair, re-streaming the query strip
every time. `Flat` and HNSW already score this way. Measured on `apple-m1pro`, benchstat
`-count=6`, nQ=32 d=128: nDoc=64 **-65.6%**, nDoc=256 **-56.8%**, nDoc=1024 **-50.2%**, geomean
**-58.0%** (all p=0.002). The `late` package had no benchmark at all, which is why this sat
unmeasured; `BenchmarkMaxSim` is new. Not bit-identical — the 8-row kernel reassociates, so a
score can move ~1 float32 ULP, the same tradeoff `Flat` and HNSW document for the same kernel.
`TestMaxSim_batchedMatchesPerPair` gates it against the per-pair reference across dims and
document lengths that straddle both the 8-row group and the 4-lane tail.


**`gpudevice`'s pasted verdict no longer counts an all-skip module as green (audit G-07).** The
per-module row already printed SKIPPED and a NOTE listed them, but the VERDICT line — the part
that ends up in a tag message and gets read months later — said "N/N applicable gpu modules
green" counting them. A module whose every test skipped for an absent fixture is evidence of
nothing about that module. The line now reports green-vs-applicable separately, names the
skipped modules, and returns INCONCLUSIVE when nothing exercised a device at all. This was not
hypothetical: on the day it was written `gpu/visionmetal` ran **0** tests and `gpu/qwenmetal`
**1**, both for missing `testdata` fixtures, and the suite printed `ok`.


**`perfgate` and `releasegate` hardened so the gate can actually fail (audit G-01..G-06).** The
audit's point was not that the gate was wrong but that it could not lose: it measured one kernel
family at one M, re-derived its floor every run, and exited 0 when it had measured nothing.
Every perf fix in this release would have shipped under a green from it. Six changes:

- **G-01 coverage.** The benchmark set was the two W8A8 M=1 families, leaving the int4 decode
  kernel, BOTH M>1 tiles, the acc64 attention kernels, the activation quantiser, the S-06
  contract kernels and `AttendTileFused` with no performance gate at all. It now also runs
  `MatmulBTW8A8Batch_prefill`, `W4A8_CanonicalVsSplitHalf`, `MatmulQKAcc64`/`MatmulAVAcc64`,
  `AttendTileFused_expKind`, `SoftmaxRowKernels`/`SiLUKernels` and `QuantizeRowInt8` — 45 rows
  where there were 6.
- **G-02 blind greens.** 0 shapes resolving the target class now exits 3 with a BLIND verdict
  instead of printing a green.
- **G-03 reproducibility.** A FAIL now has to reproduce on a second interleaved measurement.
  Previously the per-run floor made a single FAIL unreproducible and "re-run until green"
  structurally available — which is what v1.37.0 did. A regression that appears once and not
  twice is now INCONCLUSIVE (exit 5): not green, not a fail.
- **G-04 release evidence.** `releasegate` now requires the CHANGELOG section to carry a
  perfgate `VERDICT` or an explicit `EXCEPTION`. Checked against history: it passes v1.39.1 and
  **fails v1.38.0**, the release that changed both ViT towers' attention schedule and shipped
  with no perfgate and no recorded exception.
- **G-05 interleave bias.** ABAB became ABBA, so a monotone drift over the run no longer lands
  entirely on one arm — the single bias the interleave exists to remove.
- **G-06 silent no-op.** A failing benchmark binary, or one producing no parseable rows, was
  swallowed (`outB, _ :=`) and reported "PASS — 0/0 shapes". Both now exit 4 with the binary's
  own output attached. Verified: a deliberately bogus regex now exits 4 where it used to exit 0.

Two of the gate's existing rows also measured the wrong thing and were fixed: `W8A8SpanShapes`
now pins its Workspace threshold so the streamed shapes measure the KERNEL rather than whether a
fork/join happened (three of them sit within a few percent of `parThreshold` on a 16-thread box,
which is why they have read BLIND at ±11-35% in every recorded run), and `GEMV_W8A8_baseline`
moved off the allocating wrapper to `MatmulBTW8A8Into` with the same pin — its ns/op included a
`make`, and at K4096_N4096 it fanned out while the Q6K kernel it is compared against runs serial.


**The activation quantiser is row-split under the fan-out instead of running serially on the
caller (audit M-03).** Every W8A8/W4A8 entry quantised all M rows in a plain loop on the calling
goroutine and only then fanned the matmul across columns, so at prefill — where M is 512+ — six
to sixteen cores idled through the whole quantise. Five call sites now share one
`quantizeRowsInto` helper that splits by row above a 65,536-element threshold. Bit-identical:
each row's max-abs and scaled round depend only on that row.

Measured where the mechanism applies (M*K >= 65,536, i.e. M >= 43 at K=1536). On
`nvidia-rtx2070s` (Ryzen 7 3700X, where the quantiser is still scalar and the audit put this at
11-16% of prefill): q&#8214;k&#8214;v M=128 **-61.4%**, gate&#8214;up M=128 **-31.1%**, geomean **-14.1%**
over the shape set. The M=1 and M=4 control shapes take a provably identical serial path and
were re-measured in isolation to confirm they do not move (p=0.878/0.645/0.279/0.878). On
`apple-m1pro` the NEON quantiser makes the same term ~1.3% of a prefill, and the measured
movement there sits too close to the harness noise floor to attribute — see below.

*Methodology note.* A NULL A/B on `apple-m1pro` — the same binary benchmarked against itself —
reports differences up to **+6.1%** and a **+3.86% geomean drift**, including one shape at
"p=0.002" where the code is byte-identical. benchstat's ± is within-run variance; thermal and
layout drift BETWEEN runs is not in it. Treat sub-10% single-shape deltas on that box as
unattributable without an isolated re-run, which is how the controls above were checked. Every
other figure in this release is far above that floor.


**Text-encoder attention is now head-parallel — another 19.6% off a long encode (audit M-05).**
The 12-head loop and both of its per-head matmuls ran on ONE core while the linears around them
used every core. That was not an oversight so much as an unanswered question: `parallelThreshold`
is 32M MACs, the per-head QK^T at headDim=64 clears it only at L >= 708, and BERT /
CodeRankEmbed / rerank all cap at maxSeq=512 — so every per-head matmul was deliberately serial,
with the threshold's own comment noting the net effect "needs an end-to-end forward benchmark on
real weights to judge — a follow-up, not guessed at here". This is that benchmark.
`BenchmarkEncode_singleLong` on `apple-m1pro`, benchstat `-count=6`: 682.9ms -> 549.0ms,
**-19.6%** (p=0.002). Together with the contract-kernel routing earlier in this release the same
benchmark has gone 800.1ms -> 549.0ms, **-31.4%**.

Bit-identical: each head reads its own slice of Q/K/V and writes its own columns of ctx, so no
reduction crosses a head. The fan-out is deliberately narrow — it declines when a compute
backend is attached (`s.mm` would be called concurrently and a device queue makes no such
promise), when the per-head matmul would itself parallelize (the cores are already busy and a
head fan-out on top would oversubscribe), and when another forward is in flight. Per-worker head
buffers come from a pool rather than sizing the per-forward arena by `numCPU`, so the serial path
pays nothing: `scores` alone is 1 MB at L=512. Gated by the full encoder suite and `-race`.


**`vision`: an unset `Config.MaxPixels` no longer disables the decompression-bomb guard, and
Gemma 4's pooler divides by real occupancy (audit C-06).** The guard read
`cfg.MaxPixels > 0 && ...`, so a `Config` literal that simply did not name the field — the
natural thing to write, and what the zero value gives — turned the check OFF entirely. An unset
security limit now resolves to the new exported `DefaultMaxPixels` (16 MP, what `Gemma3()`
already used); a caller who wants a larger bound sets a larger number. Separately,
`Gemma4Encoder.averagePool` scaled every bucket by `1/(k*k)` regardless of how many patches
landed in it: the divisibility check guarantees the grid splits into whole buckets but not that
`positionIDs` densely covers it, so a sparse or padded patch set left a bucket under-filled and
scaled toward zero — a mean that is quietly wrong rather than an error. It now divides by the
bucket's actual count, identical to the old constant whenever every bucket is full (the only
case today's single-image path produces).


**`gpu/qwencuda`: a write-after-read race on the ViT segment bounds, and the same hazard closed
generally in `Buffer.upload`/`CopyDevice`/`UploadBatch` (audit C-01).** The encoder uploaded new
per-patch attention bounds INSIDE the layer loop whenever the block kind switched. `gpu.Upload`
copies on the legacy null stream and synchronizes AFTER the copy, which orders it before later
launches — the read-after-write race that sync was written for — but nothing ordered it after
EARLIER ones, and the queue's stream is `CU_STREAM_NON_BLOCKING`, which by definition does not
order against the null stream. So at the first full-attention block (layer 7 in Qwen2.5-VL) the
host issued full-image bounds while layers 0-6 were still queued; the DMA could land under them
and their `attention_seg` would read `n = s1-s0` up to the whole image with shared memory sized
for `MaxWinSeg` — an out-of-bounds shared write, i.e. garbage or a context-killing fault. Both
bound pairs are now resident and uploaded once before the first launch, with the layer loop only
choosing which to bind: the hazard is removed by construction rather than by adding another
sync, and it restores the "ONE Sync per forward" property the file's header claims (the old form
made 14 full-device syncs). Independently, `Buffer.upload`, `CopyDevice` and `UploadBatch` now
synchronize BEFORE the copy as well as after, closing the same write-after-read shape for every
other caller.

Verified on `nvidia-rtx2070s` (RTX 2070 SUPER, Ryzen 7 3700X): `gpu` 42 passed, `anncuda` 17,
`qwencuda` 3, `enccuda` 5, `visioncuda` 3, zero failures, with GPU≡CPU cosine **1.000000000** and
identical worst-case deltas before and after — as expected, the fix removes a race without
changing arithmetic. NOTE the tiny fixture cannot expose the original defect (each layer's GPU
work is shorter than its own enqueue, so the queue never builds); the parity tests passing is
necessary, not sufficient, and this is recorded rather than claimed as proof.


**The ViT towers no longer pay f64 `math.Exp` per attention score — the fused-attention kernel is
1.43-1.73x faster, growing with patch count (audit M-09).** P6a moved the towers onto
`AttendTileFused`, whose f64 `math.Exp` and f64 score-scale pass are part of the bit contract
goinfer's raw-bit gate depends on — but the vision towers gate at COSINE, not bits, and before
P6a they ran the f32 `expF32Core` that item 13 chose for them (measured -30.6% on the 576-patch
tower at the time). New `linalg.AttendTileFusedContractExp` keeps P6a's fused schedule and takes
the exponential from the S-06 contract kernel (vectorised NEON/AVX2, batched over the score row
rather than called per element) with an f32 scale pass; the three towers use it.
`AttendTileFused` itself is untouched and `TestAttendTileFused_bitIdenticalToGoinferRef` still
passes, so goinfer's contract is unaffected.

Kernel, `apple-m1pro`, benchstat `-count=6`, hd=80, full bidirectional attention:
np=196 **-30.0%**, np=576 **-39.2%**, np=1024 **-41.0%**, np=2048 **-42.2%** (all p=0.002) —
the ratio rises monotonically with np, as the closed form predicts.

END-TO-END THE EFFECT IS MUCH SMALLER THAN THE AUDIT'S HEADLINE, and the reason is structural
rather than a measurement problem: attention is O(np^2) while the projections and MLP around it
are O(np), so the exponential's share of a tower grows with patch count. On the in-tree tower
fixtures the whole-forward numbers are `SiglipTower/p196_h512` **-4.4%** (p=0.002) and
`/p576_h768` **no significant change** (p=0.485). The audit's "the exp costs more than the
attention MACs" is an so400m claim at np=4096, which no fixture in this repo can exercise — the
largest is np=576. The kernel sweep above is the evidence for the mechanism; the tower numbers
are the honest end-to-end figure at the sizes we can actually measure.

The running-max correction stays f64 `math.Exp` deliberately: once per (row, key block) rather
than per element, so it is free, and it rescales the whole accumulator — the one place the extra
accuracy is worth having. Gated at cosine on all three towers: SigLIP **1.00000000**,
Qwen2.5-VL **1.00000000**, Gemma 4 **1.000000000**.


**The encoder and vision towers now actually run the SIMD transcendental kernels — 15.9% off a
long text encode, 28.7-42.7% off a SigLIP tower (audit M-07, M-06, M-10).** Three findings with
one root: the `*Into` activation family (`SiLUInto`, `GELUInto`, `GELUTanhInto`,
`SoftmaxRowInto`) vectorises ONLY under `GOEXPERIMENT=simd` — a build this library cannot require
of importers, and one `docs/task-archsimd-eval.md` ruled out as a shipping path — while the
hand-written NEON/AVX2 kernels landed in v1.37.0 sit behind a separate `*ContractInto` API that
had **no callers outside `linalg/`**. Every softmax, SiLU, GELU and GELU-tanh in `encoder/` and
`vision/` ran the scalar Go loop in every shipped build, which `docs/internal/cpu-acceleration.md`
items 7-14 described as landed wins. Ten call sites are now routed. Separately, `swigluMLP`,
`swigluMLPQ8` and `layerNorm` in `encoder/`, and every norm and activation in `vision/`, ran
single-core while the matmuls around them fanned out; they now take a row split (a new
`vision.parallelRows`, the twin of encoder's).

Measured on `apple-m1pro`, quiet box, benchstat `-count=6`: `BenchmarkEncode_singleLong`
800.1ms -> 672.6ms (**-15.9%**, p=0.002); `BenchmarkSiglipTower/p196_h512` 149.7ms -> 85.7ms
(**-42.7%**), `/p576_h768` 830.5ms -> 591.8ms (**-28.7%**), geomean **-36.1%** (both p=0.002).

Numerics: the row splits are exactly bit-identical (every reduction is row-local — the
distinction from dead-ends §8.4, which rejected a *SIMD* layernorm because vectorising the fold
re-associates an f64 sum). The kernel routing is NOT bit-identical: measured max ABSOLUTE
deviation 4.8e-07 (SiLU) and 2.4e-07 (both GELUs) over 200k normal inputs, ~2 ULP at unit
magnitude. Raw ULP counts look far worse (up to 8.7e8) but that is a near-zero artefact — GELU
crosses zero, so tiny absolute deltas straddle the sign bit; absolute error is the right metric
for an activation feeding a matmul. Gated end to end: `TestSiglipEncoder_parity` cosine
**1.00000000** (max abs diff 1.669e-06), `TestQwenVisionEncoder_parity` cosine **1.00000000**
(6.706e-07), plus `TestGoldenFixture_cosine`, `TestBERT_parity`, `TestGTE_parity`,
`TestCrossEncoder_parity`, `TestSPLADE_parity` and `TestModelQ8_cosineMatchesF32`.

Also adds `linalg.SoftmaxRowScaledContractInto`, which did not exist — attention softmax is the
largest single term in M-07's bound, so the fused scaled form needed a contract entry. It applies
the scale as its own pass and calls the contract softmax unchanged, so cross-architecture
bit-identity comes free rather than having to be re-earned by a second fused kernel.

**The three vision fixture-generation scripts wrote to `scripts/testdata/`, not `testdata/`.**
`pin_siglip_vision.py`, `pin_qwen25vl_vision.py` and `gen_siglip_bench.py` resolved their output
as `dirname(__file__)/../testdata`, which is `scripts/testdata` — a directory no Go test reads
(`pin_bge.py` had it right, via `REPO_ROOT`). So following the skip message's own instruction to
"run scripts/oracle/pin_siglip_vision.py" did not fix the skip, and
`TestSiglipEncoder_parity`, `TestQwenVisionEncoder_parity`, the two Gemma 4 real-checkpoint
parity tests and `BenchmarkSiglipTower` had been silently skipping. With the paths fixed, the
regenerated goldens are **bit-identical** to the committed ones (the scripts are fully seeded),
`vision` goes from 29 passed / 5 skipped to 31 / 3, and `gpu/qwenmetal` from 1 / 3 to **4 / 0** —
which retroactively gives the v1.39.x C-02 threadgroup-budget fix real end-to-end coverage.


**Metal: an aborted dispatch is no longer silent (audit C-02).** `waitUntilCompleted` returns
CLEANLY from a GPU fault, and the fire-and-forget `Queue.Run1D`/`Run2D`/`Run1DBatch`/
`Run1DBatchTG` helpers committed, waited and returned without ever reading the command buffer's
status — so an aborted dispatch left the output buffer holding its previous contents and the
caller read that as a result. In the Qwen ViT that meant `e.att` keeping the previous layer's
values and the forward returning a plausible, wrong hidden state. New `mustCmdBufOK` latches the
terminal status at all four sites and panics with the `NSError`; it panics rather than returning
because those helpers return nothing and adding errors would break every caller, it matches
`MustBuf` (this package's existing answer to an unrecoverable device failure), and it composes
with the callers that now recover. `qwenmetal.ForwardViT` additionally declines up front when
`AttentionSeg`'s threadgroup scratch would exceed `MaxThreadgroupMemoryLength()`, which is the
documented obligation on that accessor. Note the real threshold is tighter than the audit's
estimate: counting the kernel's two STATIC threadgroup arrays (`smax`/`ssum`, `ViTBlock` floats
each) alongside the dynamic score row, a 32 KiB device caps the segment at **7680**, not 8192.

**`gpu/annmetal` recovers device OOM into an error instead of panicking (audit C-04).**
`NewI8Index`, `ScoreBatch` and `TopKBatch` allocate buffers large enough to exhaust device memory
— `TopKBatch`'s score matrix alone is 1 GB at N=1e6, M=256, the advertised shape — and the device
layer reports exhaustion as a loud `MustBuf` panic. `anncuda` has recovered that into an error at
all three of its sites since it shipped; `annmetal` did not, so an oversized corpus or batch
panicked out of `EnableGPU`/`QueryBatch` instead of honouring `ann.Backend`'s "falls through to
the tiers below on any error". Fixed at all three sites, and unlike `anncuda` the buffers are
declared before the deferred cleanup so a partial allocation is released rather than leaked — on
the one path where device memory is by definition already short. (`anncuda` should get the same
treatment; it needs a CUDA box to verify.)


**`bm25` WAND pruning no longer accepts `B > 1`, where its upper bound is unsound (audit C-03).**
`wandUsable` admitted any `B >= 0`, but the bound is evaluated at `minNorm` and assumes the
denominator `tf + K1*(1-B+B*norm)` keeps one sign across a posting list. For `B > 1` the `1-B`
term is negative, so on a corpus with skewed document lengths that denominator can cross ZERO
inside the list's range: the true impact is unbounded near the crossing and negative past it,
while the value computed at `minNorm` bounds nothing. Reproduced before the fix — 200 long
documents plus 20 two-token documents sharing a term, `K1=1.5 B=2.0` — `TopK` returned **zero**
results where the exhaustive scan returns ten. Silent and total, not a reordering. `B > 1` now
takes the exhaustive path like `K1 < 0` and `B < 0` already did; `0 <= B <= 1` (the standard
BM25 range, and every default) is unaffected. `TestWAND_bGreaterThanOneMatchesExhaustive` is the
regression, and `TestWAND_declinesWhenBoundUnsound` gained the two `B > 1` rows.

**`linalg.Workspace`'s weight-only Q8/Q4 dequant scratch is now separate from the activation-scale
buffer (audit C-05).** `QuantizeActivations` returns views into the Workspace's `f32` scratch and
documents their lifetime, but `MatmulBTQ8Into`/`MatmulBTQ4Into`'s serial paths took their
dequantized-weight-row scratch from that same buffer via `f32Buf`. When the buffer was already
large enough the slice did not GROW it — so the documented "valid until the next call that grows
the scratch" rule was satisfied while the scales were overwritten in place with dequantized
weight values. Measured on the fixture: held scales `[0.0225, 0.0190]` came back as
`[127, -57]`. Latent (no in-tree caller interleaves this today) but reachable by the `FlatI8`
paged-scan pattern or a mixed int8/W8A8 model on one Workspace. The spans now use a dedicated
`deqBuf`, and the doc comment states the real rule. `TestWorkspace_quantizeActivationsSurvivesWeightOnlyMatmul`
gates it — and warms the Workspace first, because against a cold one the growth allocates a
fresh array and the defect hides.


**`linalg.MatmulBTW8A8Batch` now reaches the S-01b W8A8 tile — 2.3-3.8x on the batched prefill
shapes (audit M-01).** `w8a8BatchSpan` carried its own column-outer loop over `dotI8`, so the
register-blocked tile that `w8a8Span` dispatches to at M>=4 was reached by the unbatched entry
and bypassed by the batched one. That is the wrong way round for the shape the tile was built
for: an `int8int8` prefill row batches q&#8214;k&#8214;v and gate&#8214;up — 30.6M of the 44.4M MACs per
Qwen2.5-Coder-1.5B layer, 69% — through the batched entry, and only down-proj (unbatched) got
the tile. `w4a8BatchOp` already routes through its span for exactly this reason; this is the
W8A8 twin. Measured on `apple-m1pro` (quiet box, benchstat `-count=6`) at goinfer's real prefill
shapes, K=1536: q&#8214;k&#8214;v -73.9% at M=4, -69.9% at M=128; gate&#8214;up -58.1% at M=4, -72.4% at
M=128; geomean **-59.4% (2.46x)**. Both M=1 controls are statistically unchanged (p=0.589,
p=0.065) — the single-token decode path does not move, which is the point. Bit-identical by
construction: `w8a8SpanRows` computes the same `float32(dotI8(...)) * aScales[i] * bScale` with
the same zero-scale short-circuit, and the tile accumulates in int32;
`TestW8A8Batch_bitIdenticalToPerOp` and `TestMatmulBTW8A8_MConsistent` gate it.
`BenchmarkMatmulBTW8A8Batch_prefill` is new and pins the shapes.

**`ann.FlatI8.Query` now shards at `Flat`'s measured threshold instead of goinfer's decode
threshold — up to 2.6x on mid-size corpora (audit M-19).** The pooled scratch `Workspace` was a
zero value, so it inherited the process-wide `parThreshold` (1<<24 MACs). That constant is
goinfer's *decode* tuning — chosen so tiny per-token projections stay serial — and it is 32x
`Flat`'s `flatParallelThreshold` (1<<19), which was measured on this exact one-query-against-n
scan shape. The int8 scan therefore ran single-core up to ~65k vectors at dim 256 while the f32
scan sharded from ~2k. One line: `sc.ws.SetThreshold(flatParallelThreshold)`. Measured on
`apple-m1pro` (quiet box, benchstat `-count=6`): every shape below the old threshold improves —
d256/N4k -16.4%, d256/N16k -51.9%, d256/N50k **-62.2%**, d768/N4k -36.5%, d768/N16k **-62.0%** —
and every shape already above it is unchanged (d768/N50k and d768/N100k both `~`). Geomean
-33.2%. Width-inert and so bit-identical: `SetThreshold` changes only the fan-out, and
`w8a8Span` produces the same result under any column split (`TestW8A8Batch_widthInert`).
`BenchmarkFlatI8QueryThreshold` is new and straddles the boundary. One unexplained residual:
d256/N100k measured +5.1% (p=0.015) on a path that is above the old threshold and should be
identical — small enough to read as drift, flagged rather than smoothed over.

`perfgate` VERDICT: FAIL — 5 regression(s) vs v1.39.1 across 27 shapes, confirmed on a second
measurement — 17/27 shapes resolve the 5.0% class. See the PERFGATE EXCEPTION at the top of this
section: all 5 are `GEMV_W8A8_baseline`/`W8A8SpanShapes` at shapes above the parallel threshold,
caused by this release's own G-08 benchmark-serialization fix comparing against v1.39.1's
unpinned (silently parallel) numbers for the same shapes — not a code regression on this path.

`vulncheck` STATEMENT: no reachable vulnerabilities in 15/15 modules at nobara-pc, 2026-09-11.

## [1.39.1] — 2026-09-10

### Fixed

**`vision.Gemma4Encoder`: `vision_config.standardize=true` is now implemented, not refused.**
v1.39.0 shipped `Gemma4EncoderConfig.Standardize` as a config field but left the behavior it
gates unimplemented — `LoadGemma4Encoder` hard-refused any checkpoint that set it, confirmed
false only on the real E2B-it checkpoint at the time. The real `google/gemma-4-26b-a4b-it`
checkpoint sets it true (a genuine per-checkpoint split, not an edge case — confirmed directly
against its `config.json`), so every 26B-A4B/31B-class vision request was completely unusable
through this encoder until now. `Gemma4VisionModel.forward`'s own placement: `(hidden_states -
std_bias) * std_scale`, applied to the pooler's already root-hidden_size-scaled output,
immediately before the embedder's RMSNorm+projection — both buffers `[hidden_size]`
(`vision_tower.std_bias`/`std_scale` in the real checkpoint). Gated at cosine **1.000000000**
(max|diff| ≈1.4e-5) against the real 26B-A4B-it vision-tower weights on synthetic patches,
matched f32 precision both sides (`TestGemma4Encoder_realCheckpointParity_26B`, the twin of
v1.39.0's own E2B gate) — this checkpoint also exercises `use_clipped_linears=false` (the
unclipped ±inf-bound path), which the E2B gate does not. `TestGemma4Encoder_realCheckpointParity`
(E2B, `standardize=false`) is unchanged and still green — zero regression to the shipped path.
Found via goinfer's own real-checkpoint end-to-end VL serving gate hitting the refusal directly.

`perfgate` VERDICT: PASS — no regression vs v1.39.0 above each shape's floor — 4/10 shapes resolve
the 5.0% class (unsurprising: this release only adds a conditional per-hidden-dim elementwise
affine, never on the already-shipped `standardize=false` path and nowhere near the GEMV/matmul
kernels this gate measures).

`vulncheck` STATEMENT: no reachable vulnerabilities in 15/15 modules at nobara-pc, 2026-09-10.

## [1.39.0] — 2026-09-09

### Added

**`vision`'s third ViT family: `Gemma4Encoder`/`Gemma4Preprocess`, the "gemma4" plain family's
vision tower (E2B/E4B/26B-A4B/31B — not the separate, encoder-free `gemma4_unified` 12B family).**
Architecturally closer to this repo's own text decoders than to the other two towers: Gemma2/3-style
sandwich RMSNorm (four independent norms per layer, not SigLIP's two LayerNorms), a gated
SwiGLU-tanh MLP (not SigLIP's plain 2-layer GELU), axial 2-D RoPE on Q/K (a learned absolute
position table is ALSO applied additively at the patch-embed stage — both are real, verified
against the real forward pass, neither is dead code), q/k/v independently RMSNorm'd per head (v
unscaled), a hardcoded attention scale of 1.0 (not `head_dim**-0.5`), and every attention/MLP
projection wrapped in `Gemma4ClippableLinear`'s real input/output clamp — confirmed load-bearing
against the real `google/gemma-4-E2B-it` checkpoint (`use_clipped_linears=true` there, with genuine
finite per-tensor bounds like `[-6.375,6.3125]`, not the harmless ±inf a disabled clamp would carry).
3×3 average pooling runs once, after all 16 layers (the encoder itself runs at full 16px-patch
resolution); the projector is one unscaled RMSNorm + one bias-free Linear
(`Gemma4MultimodalEmbedder`). `Gemma4Preprocess` implements the real aspect-ratio-preserving tiling
rule (`get_aspect_ratio_preserving_size`) — resize to the largest multiple-of-48
(`pooling_kernel_size × patch_size`) dimensions within a caller-chosen soft-token budget
(`{70,140,280,560,1120}`), aspect ratio preserved by one uniform scale factor, each axis rounded
down independently.

Every load-bearing detail was checked against the real E2B-it safetensors header, not assumed from
source reading alone — this is what caught the real clip bounds above, and the position table's
actual on-disk shape (`[2,10240,768]`, one tensor spanning both axes, not two separate tables).
Gated at cosine **1.000000000** against a tiny-random `Gemma4VisionModel`+`Gemma4MultimodalEmbedder`
checkpoint (`TestGemma4Encoder_tinyGoldenParity` — exercises every component including the real
clamp) and cosine **1.000000000** (max|diff| ≈6.9e-6, pure f32 rounding noise across 16 layers)
against the real `google/gemma-4-E2B-it` vision-tower weights on synthetic patches, matched f32
precision both sides (`TestGemma4Encoder_realCheckpointParity`). The aspect-ratio tiling formula is
separately cross-checked numerically against the real HF function on five width/height/budget
combinations (`TestGemma4AspectRatioSize_matchesRealFormula`). Pixel-level resize parity (PIL
bicubic vs this repo's bilinear) is a known, explicitly deferred gap — the same one `encoder.go`'s
SigLIP preprocessing already carries — not attempted here.

CPU only; no `ResidentEncoder`/GPU backend yet (SigLIP and Qwen2.5-VL both have one). The decoder-
side integration (goinfer: an "embed-by-vector" seam for gemma4's own forward path, per-layer-
embedding PAD-token substitution at multimodal positions) and the full serving/generation wiring
are separate, goinfer-side work — see goinfer's `docs/multimodal.md` P7 entry.

`perfgate` VERDICT: PASS — no regression vs v1.38.0 above each shape's floor — 5/10 shapes resolve
the 5.0% class (unsurprising: this release adds new files calling existing `linalg`/`WeightMat`
kernels, none of which changed).

`vulncheck` STATEMENT: no reachable vulnerabilities in 15/15 modules at nobara-pc, 2026-09-09.

## [1.38.0] — 2026-09-08

### Changed

- **`vision`'s two ViT towers (SigLIP/`encoder.go`, Qwen2.5-VL/`qwen_encoder.go`) now run
  attention through `linalg.AttendTileFused`, head-parallel, instead of a serial
  materialize-QKᵀ→softmax→scores·V loop per head.** This is the same fused schedule and the
  same per-worker-serial-`Workspace` fan-out goinfer's own text-decoder prefill already uses
  (`decoder/forwardn.go`'s `attendBatchedHeads`) — ported to the tower rather than invented for
  it, including its documented gotcha: a head-parallel goroutine must route its matmuls through
  a private serial `*linalg.Workspace`, not the package-level `linalg.MatmulBT`, or it
  double-parallelizes against `MatmulBT`'s own internal column fan-out. Bidirectional attention
  (every row's key range is the whole tile) needed no change to `AttendTileFused` itself —
  `lo=0, hi=n-1` for every row was already handled by its existing block-skip logic. Qwen's
  `cu_seqlens` window/full-attention segmentation is unchanged; fusion applies per segment,
  inside the existing segment loop, with a per-worker scratch buffer resized (not reallocated)
  to the longest segment in the call.
  Both existing real-checkpoint parity gates hold at their current thresholds — `vision`'s
  fused schedule is documented as *not* bit-identical to the materialized path it replaces (the
  running-max rescale re-associates the softmax denominator), so this was a real measurement,
  not an assumption: `TestSiglipEncoder_parity` (f32 cosine 1.00000000, was already ≥0.9999;
  int8 W8A8 0.99996609, ≥0.99) and `TestQwenVisionEncoder_parity` (pre-merge and merged f32
  cosine 1.00000000 on both, ≥0.9999999 — the tightest bar in the suite) both pass unchanged,
  confirmed additionally under `-race`. First slice of `docs/multimodal.md`'s P6 ("route the
  tower through existing kernels") — CPU only; CUDA and Metal need genuinely new non-causal
  kernels and a new tower weight-quantization pipeline, out of scope here and tracked
  separately.

## [1.37.0] — 2026-09-06

### Added

**A numeric contract for the f32 transcendentals, and hand-written NEON and AVX2 kernels that
obey it.** Five new entry points — `ExpContractInto`, `SoftmaxRowContractInto`, `SiLUContractInto`,
`GELUTanhContractInto`, `GELUContractInto` — each selecting the fastest conforming implementation
for the build.

**The contract is the point, not the kernels.** Every multiply-add in these paths is a
correctly-rounded f32 fused multiply-add: on every architecture, in the assembly and in the Go
fallback alike. That matters because `exp.go`'s existing Horner chains are *not* pinned — Go fuses
them into FMADD on arm64 and does not below `GOAMD64=v3` on amd64, so the same source has been
producing different bits per architecture, and the file's own comment already recorded the
symptom.

Go has no f32 FMA (`math.FMA` is float64-only), so the Go path reaches one through f64. That is
exact rather than approximate, for two reasons, and the second is what makes it portable:

1. an f32×f32 product needs ≤48 significand bits and f64 has 53, so the product is **exact** in
   f64 — and therefore whether the compiler contracts the inner mul-add is *irrelevant*, since
   rounding an exact product is the identity;
2. rounding the f64 sum on to f32 is a double rounding, 53→24, innocuous because the intermediate
   carries ≥2p+2 = 50 bits.

Verified against `math/big` at 200-bit precision on adversarial inputs — 60 binades, plus cases
forcing total cancellation and extreme scale mismatch, which is where a double rounding would show.

**The cross-architecture golden is the result to take away.** Every other gate here proves a
kernel matches its scalar oracle *on the machine it ran on*. `TestContractCrossArchGolden` hashes
every entry point's output over a fixed deterministic input set and compares it to a **constant** —
the only way to compare across instruction sets, since no process can execute both. That constant
was computed on an M1 running NEON kernels and it passes on a Zen 2 running AVX2 kernels. **A
golden generated on one machine is valid on the other.**

Speed, n=8960 (one gate row), median of 3:

| kernel | M1 Pro | 3700X |
|---|--:|--:|
| exp vs the f64 `math.Exp` consumers call today | **11.8×** | **27.6×** |
| exp vs the shipped f32 `expF32Core` | 4.3× | 8.8× |
| SiLU vs f64 | 10.5× | 6.6× |
| softmax vs shipped `SoftmaxRowInto` | 2.1× | — |
| GELU-tanh vs shipped `GELUTanhF32` | 3.7× | **3.6×** |
| GELU-erf vs shipped `GELUF32` | 3.1× | **5.1×** |

**Softmax pins its summation order**, because a denominator is a reduction and its value depends
on the order of the adds: four f64 lane partials, element *i* into `partials[i&3]`, folded by the
fixed tree `(p0+p1)+(p2+p3)`. The scalar reference is written that way too, even though nothing
forces a Go loop to be, so that it can serve as the oracle.

**`GOAMD64` needs no pinning for these paths**, which answers a finding the SIMD audit raised as
open. Dispatch is a runtime check (`hasAVX2`, which already requires FMA3 and OS YMM state) and the
scalar fallback is bit-identical, so a v1 build and a v3 build produce identical output and differ
only in speed. That is stronger than a pin, because a pin can be forgotten by whoever builds the
binary.

**What this is worth end to end is much less than the kernel ratios, and is measured rather than
extrapolated.** On arm64, swapping a consumer's f64 transcendentals for these moved CPU prefill by
**1.03–1.09×** — 3–8% — because the transcendentals were never more than a tenth of the work once
the fan-out was parallelised. Both numbers are true at once: the kernels are ~10× and the system is
~1.05×. The amd64 end-to-end figure is not yet measured.

**Both architectures now have the full kernel set.** tanh and erf were initially left on the
scalar contract on amd64 on the grounds that they are the gemma-family activations, off the path
the share measurement covered. That was a deferral rather than a reason, and building them cost
little: the expensive parts — the contract, the oracle, the golden — already existed, so the
marginal work was the assembly plus a bit-identity gate that the golden then checked for free.
The amd64 numbers above are the result. Every entry point is now accelerated on both.

Nothing in this package routes to the new entry points yet; they exist for consumers to adopt
deliberately, since adoption changes bits by ≤4 ULP and is a goldens decision.

### Fixed

**The NEON tanh kernel returned −0 where the contract returns +0.** `tanhF32ContractNEON` took the
result's sign from x's sign BIT, but the scalar contract branches on `x < 0` — and −0 < 0 is false,
so the contract treats −0 as positive and returns +0. Exactly one input in the whole f32 domain,
and the kernel's own comment asserted the opposite ("both give a signed zero"). Both kernels now
clear the sign where |x| is zero, via an integer compare that is exact because |x| has all-zero
bits only for +0.

**No caller was affected**, and that is measured rather than argued: the only public consumer of
the tanh kernel is `GELUTanhContractInto`, whose wrapper multiplies by 0.5·x — which is −0 at that
input regardless — so both the old and the new kernel produce −0 there. The defect was confined to
the kernel-versus-contract invariant.

**Why it shipped, which is the part worth keeping.** Three separate gates cover this kernel and
none of them contained −0: every input set was built by arithmetic (`base + d*step`, a seeded
normal draw) and none of those expressions ever yields a negative zero. It surfaced only when the
amd64 twin was written and its test happened to include `math.Copysign(0, -1)`. Both zeros are now
explicit in the NEON tests and in the cross-architecture golden's input set — which is why
`contractGolden` changes in this release. **A golden is only as good as the inputs it is computed
over, and a hash cannot tell you what it never hashed.**

Also moved `BenchmarkGELUTanhKernels` and `BenchmarkGELUErfKernels` out of the arm64-only bench
file. They call nothing arch-specific, and sitting there meant amd64 had no measured number for
the tanh/erf side of the contract at all.

### Release gates

`releasegate`:

```
VERDICT: PASS — v1.37.0 — 4/4 checks passed
```

`vulncheck`, `nobara` (Ryzen 7 3700X, linux/amd64):

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at 8f053c2 (2026-09-07T01:04:27Z)
```

`perfgate`, `nobara`, working tree vs v1.36.0 interleaved. **The first run FAILED and it is
recorded here rather than replaced by the passing ones**, because a gate that is re-run until it
goes green is not a gate:

```
run 1: VERDICT: FAIL — 1 regression(s) vs v1.36.0 across 10 shapes
run 2: VERDICT: PASS — no regression vs v1.36.0 above each shape's floor — 4/10 shapes resolve the 5.0% class
run 3: VERDICT: PASS — no regression vs v1.36.0 above each shape's floor — 4/10 shapes resolve the 5.0% class
```

The flag was `BenchmarkW8A8SpanShapes/K2048_N2048` at **+8.35%** against a ±4.39% floor. Judged
noise on three independent grounds, in increasing order of how much they actually prove:

1. **No source change can explain it.** Every commit in `v1.36.0..8f053c2` adds new `linalg/exp_*`
   files — 3585 insertions, zero deletions, nothing within reach of the W8A8 span path.
2. **The same binary varies by as much as the effect.** `cur` for that shape read 0.117ms, then
   0.106ms, then 0.105ms across the three runs. The 8% being attributed to a code change is
   inside the run-to-run spread of code that did not change.
3. **The delta flipped sign at the same magnitude**: +8.35%, −0.79%, −8.29%. A real regression does
   not come back as an equal-and-opposite improvement.

Note also that runs 2 and 3 do NOT by themselves refute run 1: their floor at that shape widened to
±18.96% and ±11.34%, which is blind to the 5% class. The refutation rests on the reasoning above,
particularly (2) — not on "two out of three were green."


## [1.36.0] — 2026-09-06

> **Release evidence.** `perfgate` was RUN for this tag, unlike v1.35.0's recorded exception:
> `VERDICT: PASS — no regression vs v1.35.0 above each shape's floor — 4/10 shapes resolve the
> 5.0% class`. Read that as the tool's own sensitivity line asks: it is BLIND to the 5% class on
> six shapes (`K2048_N2048` ±13.6%, `K4096_N4096` ±10.4%, `K1536_N8960` ±8.6%, `K2048_N2048`
> ±25.7%, `K3584_N4096` ±34.8%, `K768_N8192` ±12.3%), so the green there is only evidence against
> a larger regression. The four shapes that DO resolve 5% were flat: −0.10%, −0.04%, −0.03%,
> +0.70%.
>
> `STATEMENT: no reachable vulnerabilities in 15/15 modules at a0d92b4 (2026-09-06T17:16:01Z)`.

### Added

- **`embed`: MXFP4 (OCP FP4, ggml type 39) exported, in BOTH block layouts** — `MXFP4Scale`,
  `DequantMXFP4Blocks` (contiguous GGUF 17-byte blocks), `DequantMXFP4Split` (the safetensors
  form, where nibbles and scales are separate tensors), `MXFP4BlockElems` / `MXFP4BlockBytes`.
  M2 of `docs/task-goinfer-kernel-moves.md`.

  **The two layouts are not interchangeable and must not be unified.** They share the block size,
  the scale encoding and the value table, so they read as one kernel with different addressing;
  byte j packs elements j and j+16 in GGML and 2j and 2j+1 in safetensors. Measured on a real
  gpt-oss expert against the validated GGUF path: **cosine 0.081 for GGML order on safetensors
  data, 1.000000 for sequential.** The wrong choice produces finite, plausibly-scaled, completely
  wrong weights without erroring. `TestMXFP4Orders_areNotInterchangeable` guards this.

  Gated raw-bit (`math.Float32bits`, no tolerance) against frozen copies of goinfer's bodies over
  all 256 e8m0 scale bytes and every 4-bit code; mutation-checked three ways.

### Fixed

- **`embed`: a comment on `e8m0ToF32Half` claimed something untrue.** It said the exact bit
  formula, rather than `2^(x-128)`, is what keeps the x∈{0,1} subnormals bit-identical to the
  reference. Measured over all 256 inputs, the two forms agree **everywhere** — 2^-128 and 2^-127
  are exactly representable as float32 subnormals. No behaviour change; the formula is still the
  right choice for being exact by construction with no libm call. The old wording would have told
  anyone simplifying it that they had broken something they had not.

## [1.35.0] — 2026-09-06

> **RELEASE-RITUAL EXCEPTION: `perfgate` was NOT run for this tag.** RELEASING.md step 2b calls
> for an interleaved working-tree-vs-previous-tag benchmark on a real box; it was skipped by
> operator decision because the box was needed elsewhere. **This tag therefore carries no
> performance evidence.** The argument for it being safe is that the change is purely additive —
> a new file, and nothing that already existed calls it — so no existing benchmark's code path
> moved. That is an argument, not a measurement, and it is exactly the shape of reasoning
> v1.17.0 was shipped on: a kernel that was numerically identical, passed every correctness
> test, and cost a consumer ~3% at a streamed shape.
>
> To close it retroactively: `git checkout v1.35.0 && go run -C tools ./perfgate` (it compares
> the tree against the previous tag, so it must be run FROM this tag to mean anything). If it
> comes back red, the remedy is a v1.35.1, not a silent edit.

### Added

- **`linalg.AttendTileFused` — a FlashAttention-style single-tile attention schedule**
  (Experimental), with `FusedAttnScratch`/`NewFusedAttnScratch`/`Fits`, `FusedAttnKeyBlock` and
  `GatherVBlockMajor`. It blocks over KEYS and folds each block into the output accumulator with a
  running max and a running sum, so the `kt × nKeys` score matrix never exists — the materialized
  schedule makes three trips through a block that is megabytes at a production tile budget.

  **It is deliberately NOT bit-identical to a materialized QK→softmax→AV**: the running-max rescale
  re-associates both the softmax denominator and the AV fold. A caller that needs bit-identity must
  not use it. That is why it is Experimental in the strong sense, and why the gate compares it
  against a frozen copy of *itself* — "the fused schedule computes what it computed yesterday" is
  the property that actually travels — with a separate cosine ≥ 0.9982 bound against
  `MatmulQKAcc64`+softmax+`MatmulAVAcc64` recorded as a sanity check and explicitly not a bit gate.

  Scratch is an explicit argument, never an internal pool: a caller running one per worker owns the
  lifetime, and a hidden pool would either allocate per call or serialise them.

  Moved from goinfer (`decoder/fusedattn.go`, P19) **body verbatim** — including two `f64 math.Exp`
  calls inside an `f32` path, which are part of the bits rather than an oversight to tidy. The gate
  proves it: substituting `linalg.ExpF32` turns the raw-bit test red. Gated over wide binades
  (2^-60..2^60, so the running max moves and the rescale path is exercised), denormals, head dims
  64/128/256, and `nKeys` either side of the 512 block boundary (511/512/513/1024/1025) plus
  K%4/K%8/K%32 tails; mutation-checked twice.

## [1.34.0] — 2026-09-03

### Added

**`MatmulBTW4A8Batch` — several int4 matmuls sharing one activation, under one fork/join.** The
W8A8 path has had `MatmulBTW8A8Batch` for a while; this is its int4 counterpart, for the same two
fusions a transformer layer offers: q‖k‖v and gate‖up. The activation is quantized once and the
goroutine fan-out is amortized across every op's columns (the concatenated `[0, ΣN)` column space
is split across workers) instead of one quantize and one barrier per matmul. Weights stay in
place, so a caller aliasing int4 weights zero-copy gets the dispatch reduction with no concat
copy. Numerically identical to calling `MatmulBTW4A8Into` once per op.

**It was measured before it was written, and the measurement changed the design twice.**

*First*, which remedy. `docs/task-simd-audit.md` §S-02 names two — this batch form and dynamic
chunking (workers pulling blocks from an atomic counter, which needs no API at all) — and says to
find out which dominates before building either. Per-shard timestamps across one fan-out show a
**start spread of 92.6 µs against a median shard duration of 57.7 µs**, with durations uniform to
1.07×: goroutine-wake stagger, not P/E-core shard skew, which would look the opposite. Putting
more work under one barrier therefore amortizes it, and does — at six workers, GB/s by matrices
per fork/join: 1 → 58.8, 2 → 68.8, 3 → 74.0, 8 → 87.4. The control that makes those numbers
readable is the single-worker sweep, **flat to within 1%**, because with one worker there is no
stagger to amortize; without it the six-worker climb could have been cache residency. Dynamic
chunking, measured in the same harness, reaches 1.135× — about half of what three matrices per
barrier gives, so it is complementary rather than a substitute, and still worth taking separately.

*Second*, the signature. Mirroring `W8A8Op` exactly — canonical packed weights only — would have
been a **regression** for the caller this exists to serve: on arm64 an int4 tensor that has been
through `RepackInt4Row4` runs the split-half 4-row kernel at ~42 GB/s against the canonical
kernel's ~24, so a canonical-only batch would have traded a 1.75× kernel loss for a ~1.2× fan-out
gain. `W4A8Op` therefore carries optional `Row4`/`Row4Scales` and the batch keeps the fast layout.
Column edges that are not quad-aligned fall back to canonical, which is a dispatch choice and
never a numeric one — the two layouts are bit-identical for the same logical weights.

Measured against what actually ships (N separate `MatmulBTW4A8Row4Into` calls, not the canonical
kernel, which would have credited the batch with a layout win it did not earn): **q‖k‖v 1.118×,
gate‖up 1.209×** at six workers on an M1 Pro.

**What this release does NOT establish is the end-to-end decode win**, and that is stated plainly
because the number is not ours to produce. S-02's ship gate is the paired 1.5B decode cell at
≥1.15× (park below 1.05×), which lives in the consumer. The per-layer saving projects to roughly
1.5 ms of a ~25 ms token — about **1.06×**, between park and ship. This is tagged so that
projection can be replaced with a measurement against a real version rather than a pseudo-version;
if it lands short, the honest follow-up is dynamic chunking on top of it, not a looser reading of
the gate.

Bit-identity is inherited rather than re-argued: the batch span hands each op's column slice to
the same `w4a8Span` the single-matrix entry point uses, so amd64's M≥4 row tiling keeps working on
the batched shape instead of being bypassed (verified by canary, not assumed). Gates cover row4
and canonical ops, M>1 where row4 declines, an `N%4≠0` op inside a batch whose others qualify, a
ragged K, the serial fast path, a forced fan-out, and width-inertness across six worker counts.


### Release gates

`vulncheck`, run on `nobara` (linux) at `daeeff9` — the prep commit above it changes only
`CHANGELOG.md`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at daeeff9 (2026-09-04T04:28:15Z)
```

`perfgate`, `nobara` (Ryzen 7 3700X, linux/amd64, load 0.00), working tree vs v1.33.0 interleaved:

```
VERDICT: PASS — no regression vs v1.33.0 above each shape's floor — 5/10 shapes resolve the 5.0% class
  BLIND on 5 shape(s): K2048_N2048(±11.3%) K4096_N4096(±8.3%) K1536_N8960(±11.3%)
                       K2048_N2048(±13.6%) K3584_N4096(±29.0%)
```

The v1.33.0 notes recorded that perfgate had silently measured against the wrong baseline because
the benchmark box had never fetched the new tag. `git fetch --tags` was run on that box first this
time, and the header line confirms the intended reference (`daeeff9 vs v1.33.0`) rather than
leaving it to be inferred from a green.

`releasegate`:

```
VERDICT: PASS — v1.34.0 — 4/4 checks passed
```

Note what perfgate does and does not cover here. Its instrument is the W8A8 span and GEMV
benchmarks at M=1, where `MatmulBTW4A8Batch` is not on the path at all — so this green is evidence
that the new API disturbed nothing, NOT evidence about the API's own speed. The numbers for that
are in the Added section above, measured separately on an M1 Pro, and the end-to-end decode figure
remains unmeasured by design.


## [1.33.0] — 2026-09-03

### Changed

**Three NEON kernels from the SIMD audit, all bit-identical to what they replace.** No API
changes; every gain is behind existing entry points, so consumers get them on a dependency bump.

**S-03 — the activation quantiser is no longer scalar.** `quantizeRowInt8Core` runs `FABS`/`FMAXNM`
for the abs-max and `FMUL`/`FCVTAS`/`SMIN`/`SMAX`/`SQXTN` for the quantise, with the original body
kept verbatim as `quantizeRowInt8CoreScalar` and used as the test oracle. Measured on an M1 Pro,
interleaved, median of 3: **12.99× at K=1536** (288 ns vs 3741) and **19.23× at K=8960** (1.51 µs vs
28.96). It runs before every W8A8/W4A8 matmul on the calling goroutine — 509k elements per token on
a 1.5B model — so it was 2–6% of a token spent in a scalar loop between parallel matmuls. Corner
cases are pinned against the scalar (NaN, ±Inf, −0, denormals, exact ties, saturation, all-zero).

**S-04 step 2 — the f64 attention kernels get NEON lane-per-output ports.** `MatmulAVAcc64` gains a
32-dim-block kernel (16 lane-pair accumulators, `FMLA` by element, `FCVTN` narrow) and
`MatmulQKAcc64` a 16-key kernel (lane = key, `ZIP1`/`ZIP2`, d ascending); the Go paths resume from
the index the kernels return and finish the tails, so a `K%4≠0` shape stays entirely in Go. Against
the Go accumulator-block form shipped previously:

| depth | AV | QK |
|--:|--:|--:|
| 130 | 2.32× | 1.68× |
| 2048 | 2.49× | 2.01× |
| 8192 | 2.46× | 1.82× |

The depth-8192 attention component — QK+AV, which is ~75% of a token at that depth — goes
**486.6 µs → 227.7 µs, 2.14×**. The audit's estimate for a NEON port was "~300 µs per head-call at
depth 8192"; the port beat its own bound.

Bit-identity here is structural rather than incidental: both operands are f32 widened to f64, so
every product is exact, and a lane running the same ascending-order chain is identical to the
scalar `FMADDD` one. `MatmulAVAcc64`/`MatmulQKAcc64` are checked against an independent strided
oracle at production shapes including nKeys=8192.

**S-07 — weight-only `int8` mode stops running one FMLA chain.** `q8Span` dequantises eight weight
rows into a scratch and uses the eight-column kernel, whose per-row lane partials and left-to-right
fold are the identical sequence `dotNEON4` produced. Measured 3.34× / 3.30× / 3.22× at M=1 across
K1536_N1536, K1536_N8960 and K2048_N152064, and **4.99× at M=4**. The parallel path's per-worker
`make([]float32, K)` is replaced by a pooled scratch on every architecture — that allocation was
~16 MB per token in `int8`/`int4Mix` modes.

### Fixed

**The row4 entry points now reject `K < group` by name.** `K=0` satisfies the `K%group==0` check
that guarded them, so it reached the span with `nGroups=0` and failed as an index-out-of-range on a
kernel internal instead of naming the caller's shape. Both `MatmulBTW4A8Row4Into` and
`MatmulBTW4A8Row4TileInto` now report it; the gate asserts the message rather than merely that a
panic occurs, because what changed is *which* panic.


### Release gates

`vulncheck`, run on `nobara` (linux) at `ffacb84`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at ffacb84 (2026-09-03T20:09:30Z)
```

`perfgate`, `nobara` (Ryzen 7 3700X, linux/amd64, load 0.02), working tree vs v1.32.0 interleaved:

```
VERDICT: PASS — no regression vs v1.32.0 above each shape's floor — 5/10 shapes resolve the 5.0% class
  BLIND on 5 shape(s): K2048_N2048(±14.4%) K4096_N4096(±7.2%) K1536_N8960(±11.6%)
                       K2048_N2048(±19.6%) K3584_N4096(±12.8%)
```

**Operational note for the next release: perfgate picks its baseline from the tags the box can
see, and it does not say which tag it wanted.** The first run of this release compared against
**v1.31.0**, silently, because the benchmark box had `main` pulled but had never fetched the
`v1.32.0` tag — the header line `working tree vs v1.31.0` was the only tell. It was re-run against
the right baseline after `git fetch --tags`. A gate that quietly measures against the wrong
reference reads exactly like a green one, so `git fetch --tags` on the perf box belongs in step 2b.

`releasegate`:

```
VERDICT: PASS — v1.33.0 — 4/4 checks passed
```

The kernel measurements quoted above were taken on the M1 Pro rather than this box — they are
arm64 assembly and amd64 keeps its existing paths — and that machine was carrying roughly 1.3
cores of ordinary desktop load, not idle. Single-threaded arms on a 6 P-core part, interleaved
A/B and median-of-3 absorb that; the ratios are the trustworthy part, not the absolute ns.


## [1.32.0] — 2026-09-03

### Added

**A register-blocked W4A8 tile for arm64, and int4 prefill gets 2.88× on the kernel.**
`MatmulBTW4A8Row4TileInto` reduces four activation rows against the four weight rows of one
row4 quad in a single kernel call — 16 outputs, 16 live f32 accumulators, the register budget
exactly filled. `WeightMat.MatmulBTW4A8Into` routes every M>1 to it automatically when the
tensor is row4-resident (`RepackInt4Row4` / `WrapInt4Row4`); M=1 decode is untouched and still
takes `dotW4A8SplitHalf4Row`. Non-arm64, non-DotProd cores, non-repacked tensors and paged-MoE
spans all keep the canonical path, unchanged.

What this removes is repetition, not arithmetic. The canonical M>1 path is a GEMV per
(activation row, weight row) pair, so the 16-byte weight load, the four-op nibble unpack and
the per-group scale broadcast are each paid M times over the same weight bytes. That is why
`int8int8` prefill has been beating `int4` by 25–33% despite moving twice the bytes: at M>1 the
byte saving is served from cache anyway while the unpack ALU cost stays. The tile pays the
unpack once per weight row per group regardless of M — 0.19 SIMD µops per MAC against 0.34.

Measured on an M1 Pro at K=1536 N=8960 (the Qwen2.5-Coder-1.5B gate/up projection), three
interleaved paired passes, median: **2.88× single-core at M≥4** (24.1 → 69.5 GMAC/s) and
**2.42–2.62× on the parallel dispatch** (96 → 251 GMAC/s aggregate). M=1 and M=2 read 1.74×
because below M=4 the tile body never runs — those rows take the shipped four-weight-row kernel
one at a time. The canonical arm sits flat at 24.1 GMAC/s at every M, reproducing its own
previously recorded 24.5–25.0, so this is a same-box A/B rather than a comparison against
another machine's numbers.

**Bit-identical to the canonical path, by construction and by gate.** For each of the 16
outputs the per-group instruction sequence is the one `dotW4A8SplitHalf4Row` already runs —
zero, SDOT low, SDOT high, SCVTF, FMLA by the broadcast group scale into a persistent 4-lane
accumulator, in ascending group — and the epilogue is the same FADDP tree. Nothing is
reassociated; only sharing changes. `TestMatmulBTW4A8Row4TileInto_bitIdenticalToCanonical`
holds it against `MatmulBTW4A8Into` over M ∈ {1..9, 12, 13} at both production projections,
with companions for width-inertness and the zero-activation-row shortcut.

**A register-blocked W8A8 tile too, and this one needs no opt-in.** `dotI8Tile4x4` reduces four
activation rows against four weight rows into 16 int32 accumulators, and `w8a8Span` hands it the
largest 4×4 rectangle of every span on arm64 — so every W8A8 caller at M≥4 gets it with no layout
change, no repack and no API change. Below M=4 (decode, and the ANN scan's M=1 queries) nothing
changes at all.

`dotI8SDOT` sat on two near-coincident limits: four int32 accumulators at ~4-cycle SDOT latency
cap it at 1 SDOT/cycle, and its 2 loads per SDOT need 2 of 3 load slots to sustain even that.
Sixteen accumulators clear the first, and sharing each load across the other tile dimension takes
the ratio to 8 loads per 16 SDOTs, clearing the second. Measured serial on one core, median of
three interleaved passes: **3.5–3.9× at M≥8 across every shape tested**, from a 6 MB
cache-resident B to a 73 MB streamed one. At M=4 — the one batch size with no reuse in the tile's
inner loop — the ratio falls with K, from 3.05× at K=3072 to 1.69× at K=5120; that is the worst
cell measured anywhere, and it is still a 1.69× win.

The multi-stream regression this could have been was checked for explicitly rather than reasoned
away. A deleted eight-column kernel (`dotI8Cols8`, v1.17.0) was measured at one cache-resident
shape, shipped on it, and lost badly wherever B streamed. The tile advances four B streams, so
the grid deliberately straddles the LLC — and the streamed rows came back as strong as the
resident ones.

Bit-identity here is free rather than argued: every partial is int32, integer addition is exact
and associative, and the int32 overflow envelope is `dotI8SDOT`'s own, unchanged.

**`TestSDOTIssuePeak` measures SDOT issue width directly: 3.98 per cycle on an M1 Pro P-core**
(12.73 G SDOT/s, 203.6 GMAC/s of int8), settling a constant that had been carried as an
assumption. It asserts the ceiling and never a floor — a reading above four pipes means the loop
was folded or the clock constant is wrong, which is the failure that has produced bogus bandwidth
numbers before, while a low reading on a busy box is not a defect and must not fail CI.

**Both tiles now have amd64 halves, measured on an idle Ryzen 7 3700X.** `dotW4A8Tile4RowAVX2`
gives the W4A8 prefill path **1.65–1.90×** (15.6 → 27.6 GMAC/s at K=1536 N=8960) and
`dotI8Tile4x1AVX2` gives W8A8 **1.17–1.44×**, both at every shape and batch size tested and with
no regression anywhere. Neither is arm64's shape: AVX2 has 16 YMM registers against NEON's 32, so
sixteen live accumulators plus their operands does not fit and the amd64 tiles block only the
activation dimension.

The W4A8 tile is excluded on AVX-512 VNNI hosts, and that exclusion is about correctness rather
than speed: `dotW4A8` prefers the VNNI kernel, which folds through two f32 accumulators where the
AVX2 kernel uses one. An AVX2-based tile running at M>1 while M=1 kept the VNNI kernel would make
the result depend on M. Neither project box has VNNI, so this is ruled out by construction.

**The W8A8 amd64 tile's first shape was measured and thrown away, which is the part worth
reading.** A 4-activation × 2-weight version costs fewer instructions per MAC (0.172 vs 0.203) and
measured 1.34–1.52× on cache-resident B — then **0.70× and 0.57× on streamed B**, a 1.75×
regression. That is precisely the failure that got the eight-column `dotI8Cols8` deleted in
v1.17.0: a kernel that interleaves weight streams where the span it replaces walks one. Measured
on the prefill cell alone it would have read as a clean 1.41× and shipped. The grid straddling the
LLC is what caught it. The shipped shape is 4 activation rows × one weight row, which leaves B's
access pattern exactly as it was — the redo `w8a8Span`'s own comment had asked for.

Worth recording alongside it: arm64's tile advances *four* weight streams and shows no such
effect. "Fewer streams" is not the rule. Measuring both cache regimes is.

The amd64 ceiling is low and was predicted before the first run: VPMADDWD stays at one per 16 MACs
however the loop is blocked and issues on a single Zen 2 port, so ~67 GMAC/s binds and `dotI8AVX2`
already sat at 72–76% of it. arm64's 3.5–3.9× does not transfer — SDOT does 16 MACs on four pipes,
VPMADDWD does 16 on one.

**Validated end to end, in the consumer.** goinfer measured its CPU prefill cell against these
kernels on a quiet M1 Pro (1.5B q4_k_m, paired and interleaved with rotating arm order, n=5,
spreads 0.9–5.6%): **1.66–1.75× before/after**, and — the thing this work existed for — int4
prefill now beats `int8int8` by 1.10–1.14× at both depths, where int8int8 had been winning by
25–33%. That inversion was the symptom; paying the nibble unpack once per weight row instead of
once per activation row was the cause. The 2.88× kernel win compressing to 1.66× end to end is
expected: prefill is not all matmul, and neither the fork/join nor the serial f32 transcendentals
were touched here.

Bit-identity held across the bump in the consumer's own gates, not just aikit's:
`TestForwardN_matchesSequential` came back bit-identical across 19,447,808 logits, and
`TestMoEExpertMajor_bitIdentical` green over 56 expert-major chunks — the cross-repo confirmation
that `decode == batched prefill == speculative verify` survives a change that re-shaped how every
M>1 quantized matmul is computed.

**New M-invariance gates for the quantized kernels**, landed before the tile rather than with
it: `TestMatmulBTW4A8_MConsistent`, `TestMatmulBTW8A8_MConsistent` and
`TestWeightMatW4A8_MConsistentAcrossRow4Dispatch` pin that an output row computed inside an
M-row batch is bit-identical to the same row computed alone at M=1. `TestMatmulBT_MConsistent`
had been the only M-invariance gate in the package and it covers f32 `MatmulBT` only. The third
is the one that matters most: `WeightMat.MatmulBTW4A8Into` sends M=1 to one kernel and M>1 to
another, which is exactly the pair speculative verify exercises when a draft proposes at M=1 and
a target verifies at M=K.


### Release gates

`vulncheck`, run on `nobara` (linux) at `0f55bae` — the prep commit above it changes only
`CHANGELOG.md`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at 0f55bae (2026-09-03T04:49:50Z)
```

`perfgate`, `nobara` (Ryzen 7 3700X, linux/amd64), working tree vs v1.31.0 interleaved. **Run
twice, both recorded, because the first run FAILED — and unlike v1.31.0's failure, this one was
REAL:**

```
run 1 (faf4b80)  VERDICT: FAIL — 3 regression(s) vs v1.31.0 across 10 shapes
                 W8A8SpanShapes/K1536_N8960       Δ=+15.53%  floor=±12.83%  REGRESSION
                 W8A8SpanShapes/K768_N8192        Δ=+8.00%   floor=±5.43%   REGRESSION
                 GEMV_W8A8_baseline/K4096_N4096   Δ=+11.18%  floor=±11.08%  REGRESSION
                 sensitivity: 4/10 shapes have a floor ≤ 5.0%

run 2 (0f55bae)  VERDICT: PASS — no regression vs v1.31.0 above each shape's floor
                 W8A8SpanShapes/K1536_N8960       Δ=-0.36%   floor=±4.75%   flat
                 W8A8SpanShapes/K768_N8192        Δ=+1.50%   floor=±2.00%   flat
                 GEMV_W8A8_baseline/K4096_N4096   Δ=+3.84%   floor=±8.75%   flat (BLIND)
                 sensitivity: 7/10 shapes have a floor ≤ 5.0% (the class this gate targets)
                 BLIND on 3 shape(s): K4096_N4096(±8.7%) K2048_N2048(±16.8%) K3584_N4096(±14.9%)
```

**The two runs are separated by a commit that fixes a real defect, which is the whole difference
from v1.31.0's double run.** There, a flagged shape reversed sign by 12 points on identical code
and its floor moved 4×, and the correct reading was shape instability. Here the flagged shapes did
not reverse on identical code — they were fixed. On the path where the S-01b tile DECLINES (M<4,
i.e. every decode call) `w8a8Span` was still making its leftover-column call with a zero-height row
range, and because that loop iterates columns on the outside, an empty row range still walked all N
columns constructing slices for zero rows. Every correctness test passed the whole time, because
the results were right, and the A/B harnesses for the tile could not see it because they measure
M≥4 where the tile engages.

The tell that this was a fix rather than a re-roll is that `K1536_N8960` did not merely go green —
it went from +15.53% at a ±12.83% floor to **−0.36% at a ±4.75% floor**, moving from BLIND into the
5% class it now resolves. A shape whose floor tightens 2.7× while its delta collapses to zero is
not drifting.

`TestSpanRows_emptyRowRangeVisitsNoColumns` gates it with no timing assertion: it hands the span a
weight slice deliberately too short for the column range, so a function that walks columns panics
and one that returns early cannot. Verified to fail on both spans with the guard removed.


## [1.31.0] — 2026-08-31

### Added

**`Tensor.Uint8s` now admits the fp8 dtypes, `F8_E4M3` and `F8_E5M2`.** This is the accessor's
existing rule applied, not an exception carved into it. Its restriction is to **byte-wide**
dtypes, and the reason is that raw bytes are only safe when there is nothing to reinterpret:
fp8 is one byte per element, so there is no endianness to get wrong, and aikit cannot offer a
typed accessor without inventing a decode convention that belongs to the caller.

The checkpoints that use these dtypes — DeepSeek V3/V3.2/V4, Qwen3-FP8 — are **block**-quantized:
the scales live in a SEPARATE tensor (`<weight>.weight_scale_inv`) covering 2-D blocks of the
weight (128×128 in both). A lone fp8 tensor therefore does not carry enough information to become
floats, which is the same argument the MXFP4 note above already makes for its `*_blocks` /
`*_scales` pair.

Header parsing already handled these dtypes; only the accessor gate refused them, so a consumer
could see `dtype=F8_E4M3` and a correct shape and then be unable to read the payload.

`BF16`/`F16`/`F32`/`I32` still refuse, and `TestUint8s_fp8Dtypes` pins both halves — a wide dtype
has a typed accessor and would hand out an endianness-dependent view.


### Release gates

`vulncheck`, run on `nobara` (linux) at `304fa83`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at 304fa83
```

`perfgate`, `nobara` (Ryzen 7 3700X, linux/amd64), working tree vs v1.30.0 interleaved. **It was
run TWICE and both runs are recorded, because the first one FAILED:**

```
run 1  VERDICT: FAIL — 1 regression(s) vs v1.30.0 across 10 shapes
       GEMV_W8A8_baseline/K2048_N2048  Δ=+3.74%  floor=±2.85%  REGRESSION
run 2  VERDICT: PASS — no regression vs v1.30.0 above each shape's floor
       GEMV_W8A8_baseline/K2048_N2048  Δ=-8.35%  floor=±11.04%  flat (BLIND)
```

**The flagged shape reversed sign by 12 points three minutes later, on the same code and the same
box, with its derived floor moving 4x (±2.85% → ±11.04%).** A regression does not become an 8%
speedup on re-run. `K2048_N2048` is an unstable shape whose characterization pass occasionally
derives a floor far tighter than its own variance and then reads ordinary session drift as a
verdict — the same shape carried ±20.18% in the v1.30.0 run and is BLIND in most.

**The mechanism check is what makes this a defensible read rather than a convenient one.** This
release changes **zero `linalg` files**; the entire executable diff is two strings added to a
switch case and one error message, in `embed`. The benchmark is a `linalg` W8A8 GEMV. There is no
path from one to the other, and "the numbers moved" would have had to overturn that to be real.

**Both runs are published deliberately.** Quoting run 2 alone would be the exact motivated
reasoning perfgate exists to prevent, and the durable finding here is not "it passed" — it is that
**K2048_N2048 must not be trusted to resolve the 5% class on a single sample.**

## [1.30.0] — 2026-08-30

### Added

**A split-half W4A8 nibble layout for amd64, and the AVX2 kernel that reads it.** The canonical
int4 packing interleaves nibbles, so every group costs the AVX2 kernel two `VPUNPCK{L,H}BW` in
its unpack prologue. The split-half layout puts weight `i`'s low nibble and weight `i+16`'s high
nibble in byte `i`, and both shuffles disappear. `dotW4A8SplitHalfAVX2` measures **1.12x, hot
(L1-resident) and cold alike** on Zen 2.

That is the first AVX2 W4A8 win after two accumulator-depth dead ends, and the two results
together identify the bottleneck: fewer instructions per group pays, deeper accumulator chains do
not, so the shuffle port — not the FMA dependency chain — is what this kernel is short of.

New API, all Experimental tier:

- `RepackW4A8SplitHalf(packed, rows, cols, group)` — portable, allocating repack.
- `(*WeightMat).RepackInt4SplitHalf() bool` — **opt-in**, never probed for or applied
  implicitly. Gated on amd64 + AVX2 + `group == 32` + `cols % 32 == 0` + **no AVX-512 VNNI**;
  returns false otherwise and is a no-op on every other architecture, so it is safe to call
  unconditionally.

  **The VNNI exclusion is the interesting half of that gate.** The canonical W4A8 dot prefers
  the AVX-512 VNNI tier added in v1.29.0 and only falls back to AVX2; the split-half kernel
  exists at AVX2 only. So on a VNNI host, opting in would swap a VNNI kernel for an AVX2 one —
  a downgrade, on precisely the newest hardware — and the two tiers accumulate differently, so
  the result would also stop matching canonical. CI found this: the equivalence test passed on
  a Zen 2 box at every shape and failed on a VNNI runner at the largest one (rel 1.09e-4).
  Declining there makes the repack a no-op rather than a silent pessimization. A split-half
  VNNI kernel would lift the restriction and is the obvious follow-up.
- `(*WeightMat).SplitHalfBytes() int` — the layout's size, which is exactly the extra resident
  memory it cost.

**Scales are not repacked.** Split-half permutes nibbles *within* a group and never reorders
groups, so one scale array serves both layouts — unlike the arm64 row4 layout, which interleaves
across rows and therefore needs its own.

**The canonical bytes are never written through.** The repack allocates; `q4`/`q4s` stay
authoritative and are never dropped, so `M > 1` and every non-AVX2 path keep working unchanged.
This is load-bearing rather than tidy: a consumer may have mmap-aliased those bytes zero-copy
from a file (goinfer's `.giw` kind=3 does), and rewriting them in place would silently misdecode
every existing bundle — no error, wrong numbers. `TestWeightMatSplitHalf_canonicalUntouched`
pins both halves of that: bytes unchanged, and the new layout a distinct allocation.

**What it is worth end to end, since 1.12x on a kernel is not a claim about a system.** goinfer
wired the repack into its int4 load path and ran an interleaved, same-binary A/B: **+2.10%
decode tok/s** on Qwen2.5-Coder-1.5B (Ryzen 7 3700X) — real, with the two arms' sample ranges not
overlapping, but bought with a second copy of every eligible tensor's nibbles (**+80%** on int4
weight bytes). goinfer parked it default-off against its own pre-registered bar. Recorded here
because the same trade faces anyone calling `RepackInt4SplitHalf`, and the honest headline is
"1.12x on the kernel, ~2% on the token, at ~80% more weight memory".

**`gpu`: `UploadBatch`** (ships as `gpu/v0.32.0`) — N host-to-device copies behind ONE
synchronize, instead of one synchronize each. In goinfer's CUDA expert cache this cut syncs by
**10.3x** and moved decode **+9.3%** (2.98 ms/token).

**`gpu`: `CopyDevice` / `CopyDeviceBatch`** (ships as `gpu/v0.31.0`) — device-to-device copy on
both backends.

### Changed

**`gpu` reports bandwidth in both conventions** (ships as `gpu/v0.31.0`). The previous figure
counted each copied byte twice (read + write); the doubling was a reporting choice, not
something the hardware did. Both conventions are now stated so a number cannot be read as the
wrong one.

### Fixed

**`linalg`: `q4SplitHalf` was flagged unused (U1000) off amd64.** The field is declared portably
but written and read only from amd64-tagged files, so `staticcheck` reported it as dead on every
other target — invisible to CI, which analyses linux/amd64, and reddening on arm64 dev machines
instead. `SplitHalfBytes` gives it a portable reader that is worth having anyway.

- **`gpu` (Metal): the OS thread is now pinned for an autorelease pool's whole lifetime**
  (ships as `gpu/v0.30.1`). An `NSAutoreleasePool` is per-OS-thread, and Go may migrate a
  goroutine between any two calls — draining a pool on a thread other than the one that pushed
  it is undefined behaviour. It presented as an intermittent `SIGSEGV` (`fault 0x10`) inside
  `objc_msgSend`, at a crash site that MOVED between runs, which is what made it look like
  flakiness rather than a defect. `Run1D`/`Run2D`/`Run1DBatch` create and drain within one call
  and pin with a `defer`; `Queue.Begin()`/`Encoder.End()` span two calls, so the pin is held on
  the `Encoder` and released only after the drain. `BeginNP` is unchanged — it owns no pool, and
  its caller owns both the pool and the pin. `runtime.LockOSThread` nests, so a consumer that
  already pins (goinfer's resident `Forward`/`BuildResident` do) is unaffected.

  Measured on an M1 Pro against goinfer's Metal suite: **20/20 runs clean with the pin; 2 of 8
  crashed with it reverted**, at two different call sites — the site migration reproducing under
  the mutation is what identifies it as the same defect rather than a coincidence.

  **Contract this makes explicit:** an `Encoder` from `Begin()` must reach `End()` on the same
  goroutine and must not be handed to another. That was always true of the pool semantics; it is
  now enforced rather than assumed.

### Release gates

`perfgate`, `nobara` (Ryzen 7 3700X, linux/amd64), working tree vs v1.29.0 interleaved:

```
VERDICT: PASS — no regression vs v1.29.0 above each shape's floor — 5/10 shapes resolve the 5.0% class
sensitivity: 5/10 shapes have a floor ≤ 5.0% (the class this gate targets)
```

All ten shapes measured flat. Read the green as "no regression above each shape's floor": five
shapes carry floors of ±7.9–26.3% and are BLIND to the 5% class, so there the green is only
evidence against a larger regression.

**The perf gate cannot see this release's headline change, and this time not because of the
machine.** It ran on the right architecture — amd64, where the split-half kernel lives — but its
instrument is `BenchmarkW8A8SpanShapes` / `BenchmarkGEMV_W8A8_baseline`, which are **W8A8**. The
split-half work is **W4A8**, and nothing in the gate dispatches to it. A flat result is therefore
the *expected* one and says nothing about the new kernel either way.

That is also the correct outcome for a different reason: `RepackInt4SplitHalf` is opt-in and no
aikit code path calls it, so the default behaviour of every existing consumer is unchanged by
this release. The evidence for the new kernel is its own A/B (1.12x kernel; +2.10% end-to-end in
goinfer), not this gate.

`vulncheck`, run on `nobara` (linux) at `f459341`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at f459341
```

(The same command on `darwin/arm64` reports `INCOMPLETE — 11 clean, 0 vulnerable, 4 unscanned`:
the four cuda backends have every file excluded by build tags on macOS, so govulncheck matches no
packages there. The linux run above is the one that scans all fifteen.)

### Measured and rejected

**`dotW4A8Fold2AccAVX2` — two accumulator chains, ~0.5% SLOWER.** Kept in the tree rather than
deleted, per this project's convention that a documented negative is worth something and a
silently reverted one is not. It also duplicated an earlier `dotW4A8Fold4AVX2` result recorded in
goinfer's dead-ends notes; the earlier explanation was the sharper one, and both now agree that
the serial fold is not this kernel's ceiling.

## [1.29.0] — 2026-08-26

### Added

**An AVX-512 VNNI tier for the int8 kernels.** `VPDPBUSD` does in one instruction what the AVX2
path spends a `VPMADDUBSW`+`VPMADDWD` pair on, and for W4A8 it also removes the separate convert
step in the per-group scale fold. `docs/internal/cpu-acceleration.md` item 4 had named this the most
promising amd64 lever since the ops-per-byte campaign, blocked the whole time on hardware. Both
dispatchers gate on CPUID+XGETBV like the existing AVX2 tier, so a CPU without the extension never
reaches the assembly.

- `dotI8` now peels three tiers — VNNI over the 64-multiple, AVX2 over the 16-multiple of what
  remains, scalar for the rest. Integer arithmetic throughout, no reassociation, so the result is
  **bit-identical on every input** to what shipped before regardless of which tiers a given length
  exercises.
- `dotW4A8` prefers a VNNI+VL kernel over the AVX2 one at `group == 32`.

Measured on a VNNI-capable Xeon at the FFN gate/up/down shape (K=5120, group=32, N=17408 — 55.7 MB,
past L3), four runs: **hot 1.226–1.280× over AVX2**, cold **1.109–1.270×**. The hot ratio is settled
(±2.2%); the cold one is real (above 1.0 in 4/4) but not settled (±6.8%) on a shared virtualized
host. Treat "~1.25× hot and measurably faster cold" as supported and any specific cold multiplier as
not. Full numbers, method and caveats: `docs/internal/cpu-acceleration.md` item 4.

**Row4 cold-touch remedies — exported, deliberately NOT wired.** `MatmulBTW4A8Row4PrefetchInto`
(software `PRFM` prefetch, parametrized distance) and `MatmulBTW4A8Row4DesharedInto` with its
`RepackW4A8Row4Deshared` / `RepackW4A8Row4DesharedScales` layout helpers (the four rows' bytes in
separate allocations instead of interleaved). Both are proven bit-identical to the production row4
kernel across five shapes and warm-intact (every prefetch distance exactly 1.000×, de-sharing
0.993×). They are **not** in any dispatch path: the cold penalty they were built to fix did not
reproduce under a corrected same-day re-measurement, so they are recorded rather than adopted, and
a caller must reach for them explicitly. See goinfer's `docs/task-zeno-compare.md`.

### Release gates

`perfgate`, `apple-m1pro`, working tree vs v1.28.0 interleaved:

```
VERDICT: PASS — no regression vs v1.28.0 above each shape's floor — 5/10 shapes resolve the 5.0% class
sensitivity: 5/10 shapes have a floor ≤ 5.0% (the class this gate targets)
```

All ten shapes measured flat (Δ between −2.47% and +0.46%, every branch `flat`). Read the green as
"no regression above each shape's floor": five shapes carry floors of ±14–21% and are BLIND to the
5% class, so there they are only evidence against a larger regression.

`vulncheck`, from CI's linux runner at `00055a9`:

```
STATEMENT: no reachable vulnerabilities in 15/15 modules at 00055a9
```

(The same command on `darwin/arm64` reports `INCOMPLETE — 11 clean, 0 vulnerable, 4 unscanned`:
the four cuda backends have every file excluded by build tags on macOS, so govulncheck matches no
packages there. The linux run above is the one that scans all fifteen.)

**The perf gate cannot see this release's headline change.** It runs on `apple-m1pro`, and the VNNI
tier is amd64-only — on arm64 those files are not even compiled in. The evidence for that change is
the correctness suite on VNNI silicon plus the numbers above, not this gate. `releasegate` v1.29.0:
PASS, 4/4, including `apidiff` Hard tier v1.28.0 → current (additive only).

### Notes for downstream integrators

**`dotW4A8` is no longer single-valued on amd64.** The VNNI kernel matches the scalar oracle to 1e-5
relative — the same bar `dotW4A8FoldAVX2` already meets — but it is *not* bit-identical to the AVX2
kernel, so an amd64 host with VNNI+VL and one without now produce W4A8 results that differ within
that tolerance. This does not reach aikit's own golden fixtures (W4A8 has no caller in `encoder/`,
`embed/` or `vision/`; it is linalg-internal), but a consumer comparing decode output **across
machines** should expect the difference. `dotI8` carries no such caveat — it is exact on every tier.

## [1.28.0] — 2026-08-24

### Added

`SpanCache.AdvisedBytes() int64`: cumulative bytes passed to the `WILLNEED` residency hint over
every miss across all `Touch` calls — what the cache asked the OS to fetch, independent of
whatever else the machine's disk is doing. The forcing function: goinfer's `.giw` kind-4 paged
decode measured a real ~25-30% throughput regression (`docs/task-zeno-compare.md`'s "At-scale
acceptance run"), root-caused to a member registering redundant spans (a tensor's unused
canonical copy alongside its row4 copy) under one key — `Touch`'s `WILLNEED` loop faults in
EVERY span under a key, so the redundant one doubled real disk I/O per miss though the kernel
never read it. `AdvisedBytes` makes that class of bug directly, durably assertable inside a
benchmark or test (bytes-advised-per-token should track the expected working set) — proof
against a bug like this one that an external tool (`iostat`, `/proc/diskstats`) can't give,
since those count physical reads shared with every other process on the box, not what THIS
cache specifically requested. Purely additive; `Stats()`'s existing (hits, misses, evictions)
is unchanged.

## [1.27.0] — 2026-08-24

### Added

`WeightMat` support for constructing an int4 tensor with the split-half + 4-row-interleaved
layout (v1.26.0's `dotW4A8SplitHalf4Row`) from bytes computed elsewhere, instead of only via
`RepackInt4Row4`'s in-RAM derivation — the forcing function is goinfer's `.giw` on-disk kind 4
(`docs/task-w4a8-neon-bandwidth.md`'s "Format follow-on"), which bakes the row4 layout onto disk
at prequant time so the paged-MoE path gets the faster kernel without an in-RAM repack (that
repack doubles resident bytes for every repacked tensor — measured, `+100%`). Additive only.

- **`WrapInt4Row4`** — `WrapInt4` plus already-repacked `q4Row4`/`q4Row4Scales` bytes, aliased
  without copying (a loader mmap-aliasing them back from a serialized bundle, or any caller that
  computed them itself rather than wanting `RepackInt4Row4` to derive them at call time). Gated on
  the same `hasDotProd` check `RepackInt4Row4` already applies before populating `q4Row4` — a real
  gap this closes: before this function existed, `RepackInt4Row4` was the ONLY way `q4Row4` got
  set, so the CPU-feature gate lived entirely there. `WrapInt4Row4` is a second way in, populating
  the field from bytes that may have been computed on a DIFFERENT machine than the one loading
  them — without its own gate, a non-DotProd arm64 core could dispatch to a kernel it cannot
  safely run. Silently keeps canonical-only (same as passing nil) when the gate fails, rather than
  erroring — a build/core that can't use row4 gets exactly what it would have gotten from a plain
  `WrapInt4` call.
- **`MappedSpanRow4`** — `MappedSpan`'s counterpart for the row4 layout: the page-aligned interior
  of `q4Row4` if it lies inside `[base, end)`, as a SEPARATE span from `MappedSpan`'s canonical
  one (a WeightMat carrying both layouts has two independently-mmap'd byte ranges, not one range
  twice). Lets a pager managing both layouts' residency (goinfer's `expertPager`/`layerPager`)
  register and account for both.

## [1.26.0] — 2026-08-24

### Added

A faster W4A8 CPU decode GEMV for arm64, plus the `WeightMat` plumbing to opt individual tensors
into it. Additive only — no existing signature changes.

- **`dotW4A8SplitHalf4Row`** (unexported kernel) — the winner of a harness campaign that started
  from a wrong premise and found a better one along the way. The original hypothesis (an
  issue-width probe reading `dotW4A8FoldSDOT` as issue-limited) did not reproduce under repeated
  measurement on a settled box; the real bottleneck was a serial `VFMLA` accumulator chain, the
  same failure mode the attention kernels above already fixed. Two independent accumulator
  chains alone measured 1.4x; combined with a split-half nibble repack (removes two
  `VZIP1`/`VZIP2` unpack instructions per group — invisible on its own until the accumulator
  stall was gone, then it compounded) and a 4-row interleave (one activation load shared across
  4 real output rows), the combined kernel measured 1.4-1.8x at the isolated-kernel level and
  1.31-1.35x in real decode (~75-81% real/isolated efficiency). Bit-identical to the existing
  per-row kernel by construction — proven exact (`==`), not tolerance, across hundreds of random
  comparisons.
- **`RepackW4A8Row4` / `RepackW4A8Row4Scales`** — one-time repack from the canonical group-int4
  layout into the split-half + 4-row-interleaved layout the kernel above consumes. The canonical
  packer, the `.giw` on-disk format, the scalar oracle, and amd64 are all untouched — this is
  purely an additional in-RAM layout a caller opts a tensor into.
- **`WeightMat.RepackInt4Row4`** — populates the optional layout on an int4-resident `WeightMat`
  (a no-op on non-arm64 builds and any shape the repack rejects: rows not a multiple of 4, cols
  not a multiple of the int4 group size). Explicit and caller-driven only, never probed for
  automatically inside a matmul.
- **`WeightMat.MatmulBTW4A8Into`** — dispatches to the row4 kernel when `RepackInt4Row4` has
  populated it and M=1, falls back to the existing per-row kernel otherwise. Chosen over a
  GPU-backend-style separate resident type: `WeightMat` is already the single choke point a
  caller's dispatch funnels through, and attaching state to the struct that owns its lifetime
  avoids external bookkeeping against a `WeightMat` with a paged/mmap-transient lifecycle — a
  `WeightMat` nobody repacked (e.g. one built over a read-only mmap span for on-demand paging)
  always takes the fallback branch automatically, no caller-side special case required.

### Notes for downstream integrators

Both new levers are measured, real, and reproduced — but the resident-memory cost of the repack
is real too: every repacked tensor keeps its canonical bytes AND gains a same-size second copy
(measured +100% on a real model's int4 weight set). `RepackInt4Row4` never drops the canonical
copy itself; a caller deciding whether the doubled memory is worth the speedup for a given
deployment is expected to weigh that per tensor, per model.

## [1.25.0] — 2026-08-23

### Added

Two new f64 attention GEMV kernels in `linalg`, built for CPU decode attention at M=1. Both are
additive; no existing APIs changed.

- **`MatmulQKAcc64`** — computes per-key query·key dot products as 8 concurrent f64 accumulator
  chains instead of one serialized fold at a time. Each output's own reduction order is
  unchanged — the interleave runs independent outputs side by side, never splitting or
  reassociating a single sum — so results are bit-identical to the existing
  `MatmulBTAcc64Strided` path. The 8-wide shape was chosen over 4-wide by measurement (4.4x vs
  3.0x). Measured 4.41x at the qwen2.5-1.5b decode attention shape on an M1 Pro, and
  depth-independent, consistent with what it is: an FMA-latency fix, not a memory fix.
- **`MatmulAVAcc64`** — computes scores·V with keys-outer/dims-inner accumulation, streaming
  each V row contiguously instead of reading one strided element per multiply. Per-dim sums
  still see keys in the same ascending order, so this is also bit-identical by construction.
  Measured 1.81x at depth 130 growing to 2.39x at depth 8192 on the same shape and box — the
  depth dependence is the expected signature of a memory-order fix, since the strided reads it
  replaces get more expensive as the KV history outgrows cache.

Correctness for both is held to exact equality, not tolerance: the new kernels' outputs are
compared `==` against the existing path across random and stress shapes including every
key-count residue of the interleave width, and the suite runs clean under `-race`.

Context, for the curious: these came out of a measured finding in goinfer that CPU decode
attention was running at serial f64 chain speed (~1.0 ns/MAC) while carrying a deliberate
exactness guarantee (decode bit-identical to batched prefill/verify, which speculative decoding
depends on). These kernels keep that guarantee and remove the serialization. In goinfer,
together with caller-side threading across attention heads, decode attention improved 3.86x at
depth 128 and 10.2x at depth 8192, with zero logit difference across the bit-identity gates.

## [1.24.0] — 2026-08-22

### Added

- **`ann.FlatI8.EnableGPUShardSplit`** — splits the corpus into a
  device-resident shard and a CPU-scored shard, scoring both concurrently
  per `QueryBatch` call and merging the per-query top-k results. Measured
  on real hardware (`apple-m1pro` Metal, `nvidia-rtx2070s` CUDA): a real
  but bounded, share/box/scale-dependent win — up to 1.46x over GPU-only
  on Metal, up to 1.17x on CUDA at N=10k, but a net loss on CUDA at N=100k
  where the GPU is already 15-40x faster than CPU alone and any CPU share
  becomes the bottleneck. `gpuShare` is an explicit, measured-not-computed
  tuning knob — see the doc comment and `docs/internal/cpu-acceleration.md`
  for per-box guidance. `Query`/`QueryFilter` are unaffected; this is
  `QueryBatch`-only.
- **The Go 1.27 `simd` elementwise family (v1.23.0's item 7) extended to
  four more kernels — Experimental tier, `GOEXPERIMENT=simd`.**
  `SiLUInto` (~2.9x both boxes), `GELUInto`/`ErfF32` (~5.2x `apple-m1pro`,
  ~4.25x `nvidia-rtx2070s`), `TanhInto`/`GELUTanhInto` (~5.1-5.6x /
  ~3.6-4.28x), and a fused `SoftmaxRowScaledInto` that eliminates the
  attention scale pass's separate O(L²) sweep under the experiment
  (~15-19% real win on both boxes, provably
  bit-identical to the two-pass sequence it replaces, not merely close).
  Also fixed: `encoder`'s own hot paths (`swigluMLP`, `bert.go`'s
  `gelu`/`geluTanh`, `gte.go`'s GeGLU) were calling the scalar per-element
  activation functions directly rather than these new batched kernels —
  only `vision`'s towers were exercising the vectorized path before this
  release. All four kernels and the fix are off by default: the
  non-experimental build is verified byte-for-byte unchanged (full
  `linalg`/`encoder`/`vision` suites, golden and cosine-parity tests,
  `-race`, and the `GODEBUG=simd=0` emulation leg all pass). See
  `docs/internal/cpu-acceleration.md` items 10-14 for the full numbers and
  per-kernel accuracy contracts.

### Changed

- **`gpu` package's type-suffixed `Buffer` API collapsed into a generic
  twin** on the Metal side (`NewBufferOf[T]`/`NewBufferLenOf[T]`/
  `Upload[T]`/`Download[T]`), mirroring the CUDA-side collapse already
  shipped in `gpu/v0.29.0`. Ships as `gpu/v0.30.0` alongside this release
  — see that tag's own notes; nothing in the root module's public API
  changed.

## [1.23.0] — 2026-08-20

### Added

- **Go 1.27's `simd` package landed for three CPU kernels — Experimental tier,
  gated behind `GOEXPERIMENT=simd`.** `linalg.SoftmaxRowInto` (~2.5-3.2x on both
  boxes, up to ~8.5x on the exp kernel alone with AVX2's 256-bit width), RoPE
  rotation (`encoder`/`vision`, ~1.4-1.9x), and SPLADE's `log1p` pooling
  (`encoder`, a new kernel ported from Cephes' verified single-precision
  `logf`, ~1.37-1.44x — no existing aikit kernel to vectorize, since Go 1.27's
  `simd` package ships zero transcendentals). **Every number here compares
  scalar Go arithmetic against vector CPU instructions (NEON on arm64, AVX2 on
  amd64) — nothing to do with this repo's GPU (CUDA/Metal) backends**, a
  separate code path measured in `gpu`'s own docs; stated explicitly since it
  was a point of confusion internally before this shipped. Off by default: the
  non-experimental build is byte-for-byte what shipped before this landed
  (verified — full `linalg`/`encoder`/`vision` suites, golden and
  cosine-parity tests, and SPLADE's real Python-parity comparison all pass
  unchanged under the experiment). A new CI job on both arm64 and amd64
  GitHub-hosted runners is the only place the experimental path is exercised.
- **`chunk/treesitter`: `WithParseTimeoutMicros`** — a functional option to
  override or disable the `Chunker`'s 1s default wall-clock parse timeout, for
  a deterministic, reproducible build (a borderline file's parse straddling
  the timeout made chunk output load-dependent across machines — ken issue
  #35). `New()` and the zero-value `Chunker` keep the previous default
  unchanged.

### Changed

- **Go toolchain bumped to 1.27.0** (all 16 `go.mod` files). Blocked once
  already: `golangci-lint`'s bundled `staticcheck` panicked on Go 1.27's own
  standard-library composite-literal syntax (`internal/poll`, Linux), not on
  anything in aikit's own code — resolved once `golangci-lint` v2.13.0 shipped
  a `staticcheck` bump; the pin (`tools/gpumod.GolangciLint`, the CI Action)
  moved from v2.11.4.

### Fixed

- **`MatmulBTQ8`'s doc comment** described the pre-P2 scalar int8→f32 widen;
  the widen has been SIMD (`dotI8AVX2`-based) since `2f0c65f`, months before
  this fix. A cross-repo audit re-filed the already-fixed widen as an open
  finding because the wrapper's comment didn't match `q8Span`'s own (correct)
  comment three lines below it.

## [1.22.0] — 2026-08-18

### Added

- **`bm25.MarshalTokens` / `bm25.UnmarshalTokens`** — a cache for the tokenized corpus
  (`Build`'s own input), not a serialized `Index`. Re-measured the cold-start cost behind
  the deferred N4 persistence question before building anything: it's almost exactly 50/50
  between tokenization (8.83ms) and `Build` itself (8.78ms), not tokenization-dominant as
  first assumed. This ships the smaller, reversible half — caching tokenization costs
  nothing on `Index`'s own compatibility surface, since `Build` still runs on load at its
  own already-cheap cost. Versioned, magic-tagged, bounds-checked reader; `Index` itself
  gains no format from this.

### Changed

- **Tier re-curation: `linalg` root (`Dot`/`MatmulBT`/int8-int4 quant kernels),
  `encoder.Backend`/`RegisterBackend`/`NewBackend`, `vision` (whole package), and `mmap`
  (whole package) graduate from Experimental to the Hard tier.** First real audit against
  `docs/internal/roadmap.md` §2.7's graduation trigger — checked goinfer's actual source,
  not just its `go.mod` — found organic, real production usage for all four (36 non-test
  files for `linalg`; goinfer's WebGPU backend + serving path for `encoder.Backend`;
  goinfer's serving path + GPU registration + demo agent for `vision`; 4 non-test files for
  `mmap`), each surviving well past the two-quiet-minors bar. Everything else in the
  Experimental list stays there — age alone was never the bar, and no other surface had
  organic external-production evidence in either goinfer or ken.
- **README's Versioning section rewritten out of pre-1.0 future tense.** aikit has been past
  1.0 for many minors; the section still spoke as if 1.0 were a future milestone. Also
  corrected rather than hid a related gap: the blob-format "tightens at 1.0" language
  implied that tightening was still pending arrival — 1.0 already passed without it landing,
  and the section now says so.

## [1.21.0] — 2026-08-18

### Added

- **`Tensor.Uint8s()` — raw byte access for the byte-wide safetensors dtypes** (`U8`, `I8`,
  `BOOL`). Block-quantized formats increasingly ship their payload as U8 tensors only the
  consumer can interpret: MXFP4 in safetensors stores packed 4-bit codes in a `*_blocks` U8
  tensor and their E8M0 exponents in a separate `*_scales` U8 tensor. aikit has no meaningful
  decode to apply — the layout belongs to the caller — so the honest accessor is the bytes,
  not a typed one that would have to guess. Until now these tensors were simply unreadable:
  every typed accessor rejects them and `raw` is unexported, which blocked goinfer's gpt-oss
  safetensors loader outright.

  Restricted to byte-wide dtypes on purpose. Returning raw bytes for an `F32` would hand out a
  little-endian-dependent view and invite callers to reimplement `reinterpretLE` badly; those
  dtypes already have typed accessors.

  **`dtypeSize` deliberately still reports `U8`/`I8`/`BOOL` as unknown.** Sizing them would
  extend the parser's shape×dtype byte-range check to files that load fine today, turning a
  previously-ignored header inconsistency in an *unread* tensor into a hard load failure for
  existing callers. `Uint8s` performs that same check itself, at read time, on the one tensor
  actually being read — a validation's blast radius belongs where the data is consumed, not
  where an unrelated file is opened.

## [1.19.0] — 2026-08-15

### Added

- **`ann.LoadHNSWMmap`** — zero-copy mmap loader for HNSW, mirroring `LoadFlatI8Mmap`'s int8
  aliasing on the higher-recall index. Bumps the blob format v3→v4: an 8-byte-aligned header
  (unblocks the float32 vector-block alias; int8-mode codes needed no alignment fix) plus a
  reserved flags word `Load` didn't have, the anti-churn mechanism for a future additive change
  without another version bump. `Load`/`LoadHNSWMmap` now share one parser
  (`loadHNSW(data, alias bool)`) so the copying and aliasing paths can't drift apart.
- **`ann.FlatBinaryI8`** — binary prefilter + `FlatI8`'s int8 rerank, compounding the memory win
  over `FlatBinary`'s exact float32 rerank (dim/8 + dim bytes vs. dim/8 + 4·dim) on top of the
  already-measured 13–26× throughput gain. `FlatBinary`'s own exact-rerank default and contract
  are unchanged — this is a new sibling type, not a behavior change to an existing one.
- **`late` package** — ColBERT-style late-interaction (MaxSim) reranking over pre-computed
  per-token vectors (`encoder.Model.EncodeTokens`, built for exactly this), explicitly scoped as
  a shortlist reranker rather than a corpus-scale index (a token matrix is ~L× a pooled vector's
  footprint).
- **`hybrid` package** — a thin, opt-in wrapper around "retrieve dense + lexical, then
  `fuse.RRF`", the four lines every hybrid-search example already hand-wires identically. Composes
  already-built indices; doesn't build them, embed, tokenize, chunk, or rerank.
- **`bm25.Index.TopKBatch` / `sparse.Index.QueryBatch`** — batch query APIs mirroring
  `ann.FlatI8.QueryBatch`'s work-stealing goroutine dispatch, for bulk workloads (an eval harness
  scoring many queries, say) — previously the visible asymmetry against the dense side.
- **`examples/splade`, `examples/vision`, `examples/colbert`, `examples/gpu-ann`** — four new
  runnable examples, each making a previously undemonstrated real capability visible: learned-sparse
  retrieval standalone; the vision package's image-as-document indexing and image→image similarity;
  ColBERT/MaxSim reranking against the same fused shortlist `examples/rag` uses; and the native-GPU
  `ann.FlatI8.EnableGPU` seam, verified end-to-end on both Metal (M1 Pro, near CPU parity at 1M
  vectors) and CUDA (RTX 2070 SUPER, ~69× over CPU at 1M vectors) — every run on both backends
  bit-identical to the CPU result.

### Fixed

- **`encoder`'s dense-GELU dispatch conflated `gelu_pytorch_tanh`/`gelu_new`/`gelu_fast` with the
  exact erf `gelu`.** All four activation names routed the dense (non-gated) MLP through the same
  erf implementation; the three tanh-family names are a different function
  (`linalg.GELUTanhF32`, already used correctly elsewhere for SigLIP's MLP). No currently-shipping
  checkpoint was affected — latent for any future Gemma-family-style addition declaring one of the
  three tanh names.

### Changed

- **Python is now boundaried by directory, and the residue is gone.** The four non-oracle scripts
  in `scripts/` are resolved: `m0_ceiling.py` struck; `shard_checkpoint.py` moved to goinfer (it
  generates a sharded fixture goinfer's `decoder/sharded_test.go` consumes and references goinfer's
  decoder — a leftover from the split). The reference generators now live in `scripts/oracle/` (the
  34 PyTorch/HF golden pins + `gen_iq_grids.py`, which dumps llama.cpp's ggml tables), and the one
  cost-basis exception in `scripts/fixtures/` (`prep_beir.py`, an HF-parquet fetch for a manual
  benchmark). `tools/scriptsguard` (CI) enforces both campaigns' claims by directory: every `.py`
  under `scripts/` must be in `oracle/` or `fixtures/`, and NO `.sh` may live under `scripts/`
  (deciding-shell gates are Go commands under `tools/`) — so neither residue can silently regress,
  derived by directory rather than a hand-kept list. Skip-message and doc references to the pin
  scripts moved with them. (The gpu/ CUDA build toolchain — `build_ptx.sh` + `nvrtc_compile.py` —
  is separate build infrastructure, out of this scope.)

## [1.18.0] — 2026-08-14

### Added

- **`MatmulBTAcc64Strided` — a strided-second-operand attention matmul, so a decoder can attend
  a KV-cache head-block in place instead of re-copying/re-transposing it into scratch every
  token.** The KV cache is `[nKeys, nKV·hd]` interleaved; QKᵀ wants a head's `[nKeys,hd]`
  (strided rows) and scores·V wants its transpose `[hd,nKeys]` (strided elements), and both are
  expressible as `b[j][k] = bMat[bOff + j·bRowStride + k·bElemStride]`. Only b's addressing
  changes — the sequential float64 reduction order is identical to `MatmulBTAcc64` — so it is
  **byte-for-byte identical** to running `MatmulBTAcc64` on a packed/transposed copy
  (`TestMatmulBTAcc64Strided_bitIdenticalToPacked`). Additive; the existing primitives are
  unchanged. Motivated by goinfer's decode, where that gather is a measured ~10% of per-token
  time at 1.5B/4k context, rising with model size and context (P1).

### Changed

- **The q8 weight-only matmul (`MatmulBTQ8`) is ~2× faster at M=1 on a large-vocabulary LM
  head.** `q8Span` widened each int8 weight row to f32 with a scalar loop the compiler does not
  vectorize; at M=1 that widen was ~68% of the function (measured, K∈{2048,3584}, N∈{152064,
  262144}). It now uses the existing SIMD widen (`dequantRowInt8`, AVX2/NEON) with scale 1.0.
  **Bit-identical** — the widen is a per-element convert×scale with no reassociation and ×1.0 is
  exact, so the output is byte-for-byte unchanged (asserted by `TestQ8Span_bitIdenticalToScalarWiden`
  across serial, parallel, SIMD-tail, and prefill paths). Measured working-tree vs pre-change
  with `tools/perfgate`: Δ ≈ −50% on all three shapes, above each shape's noise floor.

- **Require Go 1.26.6** (was 1.26.5). Picks up the go1.26.6 standard-library security
  fixes for `net/http`, `crypto/tls`, `net/url`, and `encoding/asn1`
  (GO-2026-5026/6090/6218/5972) — govulncheck flagged them reachable in the internal
  `benchmarks` harness; every shipped module scanned clean either way.

### Fixed

- **The eight `gpu/*` backend modules pinned a stale root version and now track the tag.**
  Each `require`d `aikit v1.17.0` while the root series had advanced to `v1.17.1` — the
  two-series scheme restated by hand in eight go.mod files, and one release forgot. The new
  `tools/gpupins` gate (CI, every push) asserts each backend names the latest `vX.Y.Z` and
  `gpu/vX.Y.Z` tag; `go run -C tools ./gpupins --fix` rewrites them from git, replacing the
  hand-edit in RELEASING.md step 3.

## [1.17.1] — 2026-08-12

### Fixed

- **The W8A8 matmul is 3–5% slower at streaming shapes in 1.17.0. Reverted.** The
  eight-column int8 kernel shipped in 1.17.0 widens the activation row once per group of
  eight output columns instead of once per column — a real arithmetic saving, measured at
  **one** shape (K=768 with a small N) and reported as +17.4%.

  What that shape hid is that the two forms walk memory differently. The previous span
  reads B strictly linearly; the eight-column form advances eight streams `K` bytes apart,
  which the hardware prefetcher handles far worse once B stops fitting in cache. Measured
  on a Ryzen 7 3700X (32 MB L3), parallel dispatch, M=1:

  | shape | B size | eight-column vs linear |
  |---|--:|--:|
  | K=768 N=8192 | 6 MB | **−31%** (the win that was shipped) |
  | K=768 N=200000 | 154 MB | +3.5% — `FlatI8`'s CPU scan over a real corpus |
  | K=3584 N=18944 | 68 MB | +5% — a 7B model's FFN |

  Both production callers are in the streaming regime. goinfer measured **~3% end to end
  on decode** and reported it against v1.17.0; this restores parity with v1.16.0 at both
  shapes, verified interleaved.

  Not replaced with a "use the wide kernel when B fits in L3" threshold, deliberately —
  that is the shape of three constants this campaign already found stale. `dotI8Cols8`
  stays in the tree with its tests and the evidence for why it is not wired, and
  `BenchmarkW8A8SpanShapes` now covers both regimes so the next attempt cannot be
  evaluated at one shape again.

## [1.17.0] — 2026-08-12

Measured on `nvidia-rtx2070s` (Ryzen 7 3700X, RTX 2070 SUPER) and an Apple M1 Pro. Every
ratio is against a ceiling measured on the machine that ran it; method, negatives and the
full decomposition are in
[`docs/internal/roofline-2026-08.md`](docs/internal/roofline-2026-08.md).

### Added

- **`gpu.Device.SMCount()`** (`gpu/v0.28.0`, linux/CUDA) — the device's multiprocessor count, so a
  launch can size its grid against *this* device instead of a constant measured on one. 0
  means "unknown", not "none". `gpu/anncuda` uses it to decide when splitting one query's
  top-k across blocks pays.

- **`gpu.Pipeline.ThreadExecutionWidth()`** (`gpu/v0.28.0`, darwin/Metal) — the pipeline's SIMD
  width, for kernels that put one SIMD group on each unit of work.

- **`bench.MinDuration` / `bench.MinWindow`** (root) — a timed loop that runs at least
  `iters` times *and* for at least 50 ms. See Fixed, below: this exists because the old
  fixed-count loop was shorter than a Go GC cycle.

- **`gpu/roofline.cu` + `TestDeviceCeilings`** (`gpu/v0.28.0`, test-only) — three device ceilings
  (streaming read, int32 multiply-add, `__dp4a`) with a self-check that the probes measure
  what they claim. Every "% of peak" in the docs above is against one of these.

- **`gpu.Device.MaxThreadgroupMemoryLength()`** (`gpu/v0.27.0`, darwin/Metal) — the device's tile-
  memory limit in bytes (~32 KiB on Apple GPUs). A dispatch whose `setThreadgroupMemoryLength`
  exceeds it aborts the command buffer, so a caller sizing threadgroup scratch from model dims can
  check against this and decline instead (goinfer audit M-11).

- **`gpu.Encoder.Err()`** (`gpu/v0.26.1`, darwin/Metal) — `WaitDone`/`End` now latch the
  committed command buffer's `status`/`error` while the cb is still alive (before the pool
  drain frees it), and `Err()` returns it. `waitUntilCompleted` returns cleanly even when a
  kernel aborts, so without this the host would trust stale results after a GPU fault;
  callers now consult `Err()` before reading a buffer's output (goinfer audit C-09).

### Changed

Performance only; every path below is gated on producing byte-identical results to the
CPU, and all of them do.

- **`ann.FlatI8.Query` selects on the device** when the backend offers it and no filter is
  set, so `k` hits cross back instead of `n` scores: **1.19× at N=200k, 1.33× at 500k,
  1.46× at 1M**. The win grows with N because what it removes is O(N). A `keep` filter
  still scores and selects on the host — the device selects before filtering, so it cannot
  be used there.

- **`gpu/anncuda` batch scoring** — the batched path ran a 16×16 tiled GEMM whose cost
  depended on `ceil(M/16)` rather than on M (6.79 ms for every M from 1 to 16 at N=200k).
  Replaced with a lane-group GEMV that stages the query tile in shared memory and strides
  over rows: **`QueryBatch` is 4.5–4.6× end to end at every batch width**.

- **`gpu/anncuda` device top-k** — was k passes over the score row, so its cost scaled with
  k while the scoring in front of it did not. Now one pass with per-thread candidates in
  registers, split across blocks when one per query would leave the device idle:
  **3.2–3.4× at k=10, 12× at batch 1**, and flat in k rather than linear.

- **`gpu/anncuda` single-query GEMV** — lane group per row retuned from 32 threads to 16:
  **19% at K=768, 34% at K=256, 15% at K=255**. 16 is not the fastest on the common
  shapes; it is the only width within 4% of the best on *every* shape measured, including
  `K%4 != 0`.

- **`gpu/annmetal`** — SIMD-group-per-row `gemv_w8a8` (**6.0–9.2×**, 27–42% of that
  device's measured bandwidth ceiling) and a parallel tree-merge `topk_rows` (**2.1×**).

### Fixed

- **`CUDA_ERROR_MISALIGNED_ADDRESS` in `gpu/anncuda`'s top-k** — the `float4` path read
  `scores + m*N` as `float4`, which is only 16-byte aligned when `m*N` is a multiple of 4.
  Any corpus whose size was not a multiple of 4 faulted at `k <= 8`, and a misaligned
  access kills the whole CUDA context rather than the one launch. Now guarded on the
  pointer.

- **Benchmark timings at small batch were wrong by up to 2×** (`bench`, and both crossover
  harnesses). The timed loop ran a fixed 10 iterations and kept the fastest; at small batch
  one iteration is ~0.1 ms, so the whole window fit inside a single Go GC cycle. Taking the
  minimum is the right defence against transient interference and cannot work when the
  interference outlasts the sample. **Published crossover numbers changed materially as a
  result** — single-query Metal at N=100k was recorded at 0.65× and is actually **0.09×** —
  so `docs/BENCH-gpu-results.md` was regenerated on both machines.

## [1.16.0] — 2026-07-31

A single additive `mmap` (Experimental) knob, requested by goinfer's MoE expert
pager. `apidiff` reports **zero incompatible changes** in every Hard-tier package
against 1.15.0; `NewSpanCache`'s existing behaviour is unchanged.

### Added

- **`mmap.NewSpanCacheWithPolicy(budget, policy)` and the `mmap.EvictPolicy` knob**
  (Experimental) — `SpanCache` can now evict by either of two policies, and the right
  one depends on the caller's DEMAND SIGNAL:
  - **`EvictMostRecent`** — scan-resistant, and **the default, so `NewSpanCache` is
    unchanged**. For a cyclic scan (an ANN paged query walking blocks 0,1,2,… every
    pass) plain LRU is pathological — the block evicted to make room is exactly the one
    wanted next round, so the cache hits 0% even at a 63/64 budget — and this pins a
    stable prefix instead (perf-campaign item 9).
  - **`EvictLeastRecent`** — classic LRU tail, frequency-aware. For a skewed-frequency
    signal (a MoE expert pager whose hottest ~10% of experts absorb ~72% of top-k picks)
    the hot set is what must stay resident; evict-most-recent throws it out the instant
    anything else is touched — measured up to **51 pp** of hit rate worse on a real
    35B-A3B trace at interactive budgets — so a frequency-skewed pager must use this.

  Pick the policy from the access pattern, not by default: the wrong one silently
  regresses hit rate (see `EvictPolicy`'s doc comment). Everything else about
  `SpanCache` — the lossless-refault contract, the resident-bytes invariant, `Stats` —
  is unchanged.

## [1.15.0] — 2026-07-31

The performance-campaign release: measured work across `ann`, `bm25`, `embed`,
`encoder`, `fuse` and `chunk`, plus the native-GPU phases. Additive only —
`apidiff` reports **zero incompatible changes** in every Hard-tier package against
1.14.0, and the ~40 new exported symbols are tier-assigned in
[README's stability tiers](README.md#stability-tiers).

> **Note on 1.13.0 and 1.14.0.** Those two tags were cut without CHANGELOG
> sections, so their changes — the native-GPU CUDA device layer and Phase-1b
> GPU-scored ANN, `FlatI8.QueryBatch`, the tiled Metal/CUDA GEMMs and the ANN GPU
> crossover harness — were never filed and are folded into this section rather
> than reconstructed after the fact. Several entries below span all three tags, so
> splitting them retroactively would mean guessing; the compare links for 1.13.0
> and 1.14.0 are listed at the bottom so the actual ranges remain inspectable.

> **Measurement provenance (2026-07 perf campaign).** Unless an entry says
> otherwise, its figures were measured on **`nvidia-rtx2070s`** (Ryzen 7 3700X, Zen 2,
> amd64 — the Phase A/B box); **`apple-m1pro`** (M1 Pro, arm64, 6P+2E, macOS) figures
> are called out where they differ. CPU-time and allocation/heap ratios transfer in
> kind across both (the absolute may move; the ratio holds — measuring-performance
> §1.34). **RSS, cold-start and page-fault numbers are OS-mediated and do NOT transfer
> between operating systems** (measuring-performance §1.35): in particular the
> `LoadWeightsQ8` peak-RSS win below is Linux-only. `ann.*.WriteTo` RSS savings are the
> different kind — they come from never allocating the blob, so they hold on any OS.

### Added

- **`ann.FlatI8.WriteTo(w)`** — streams the index to a writer instead of
  building the whole blob first. **Transient allocation drops 52.0 MB → 4.1 KB**
  on a 200k×256 index, and peak heap halves (100.0 → 50.4 MiB) because
  `MarshalBinary`'s blob is as large as the index it serializes. Implements
  `io.WriterTo`, so `os.File`, `bufio.Writer` and `io.Copy` pick it up
  automatically. Bytes are identical to `MarshalBinary`, gated byte-for-byte.

- **`embed.LoadMmap(dir)`** — loads a Model2Vec model with `model.safetensors`
  memory-mapped instead of read onto the heap. **Peak heap falls 5.8× and
  allocation 4.6×** on a 64 MB checkpoint (cold start 75.8 → 13.0 MiB peak, 82.4
  → 18.1 MB allocated), while **time-to-first-result rises 17%** (`nvidia-rtx2070s`;
  the page-fault cost is OS- and storage-dependent, so this one number does not port —
  measuring-performance §1.35) — mmap defers the page faults to the first `Encode`, and
  faulting 64 MB in costs more than reading it sequentially from a warm page cache.

  A footprint option, not a speed one: take it under a memory cap, leave it for a
  short-lived CLI. Additive, so no existing caller changes behaviour. Vectors are
  bit-identical to `LoadFromFS`, gated over a full corpus.

- **`embed.StaticModel.EncodeBatch(texts, concurrency)`** (perf campaign A1) —
  encodes a corpus concurrently, returning one vector per input in input order.
  `concurrency <= 0` means `runtime.NumCPU()`, matching
  `encoder.Model.EncodeBatch`. **8.21× at NumCPU** on an 8C/16T box (295 → 35.9
  ms over 1,557 chunks), which makes a whole index run **3.53×** faster.

  Until now `Encode` was the entire public encode surface, so every caller —
  including both shipped examples, now updated — wrote a serial loop over a
  corpus. Results are **bit-identical** to that loop: `StaticModel` is immutable
  after load and `Encode` touches no shared mutable state, asserted by exact
  equality over a full 1,557-chunk corpus at eight concurrency settings.

  Measured scaling: 91% of linear at 2 workers, 87% at 4, 78% at 8 physical
  cores, with SMT worth a further 1.31× to 16 threads.

- **`ann.FlatBinary`** (perf campaign item 38) — a two-stage retriever: a 1-bit
  sign-quantized Hamming prefilter over the whole corpus, then an exact float32
  rerank of the survivors. Same `Hit` / `Query(q, k)` shape as `Flat` and
  `FlatI8`. **13–26× faster than the exact scan** (geomean 18.6×; 115.6 ms →
  4.78 ms at dim 768, 1M vectors), with allocations down 55%.

  **This is the package's first approximate index** — `Flat` and `FlatI8` both
  score every vector. Recall@10 is 1.00 at the default `DefaultOverquery` of 16
  on a real Model2Vec corpus, but the true top-k *can* be missed; scores are
  exact. `k <= 0`, `k >= Len`, or `Overquery·k >= Len` are exact, hit for hit.
  Constructors: `NewFlatBinary(vecs)` and `NewFlatBinaryOverquery(vecs, n)`.

- **`encoder.CrossEncoder.ScoreBatch(query, docs, concurrency)`** (perf campaign
  item 28) — scores one query against many documents, returning label 0's logit
  per document in the caller's order. **7.56× over a `Score` loop** at 50
  documents (6.16 s → 814 ms) with allocations down 87k → 12.1k, from
  document-level parallelism plus longest-pair-first scheduling. Scores are
  bit-identical to `Score`.

- **`ann.HNSW.WriteTo(w)`** — streams the index to a writer instead of building
  the whole blob first, mirroring `FlatI8.WriteTo`. On a 50k×256 index
  **transient allocation drops 131.0 MB → 65.5 KB** (1999×) and cold-process peak
  RSS falls **181.3 → 125.5 MiB** — the saving is one whole copy of the index, so
  it grows with the index (~3.1 GB at 1M×768). Implements `io.WriterTo`, so
  `os.File`, `bufio.Writer` and `io.Copy` pick it up automatically. Serialized
  bytes are unchanged and SHA-256-gated against the previous format.

  It is also faster — **1.68×** f32, **8.02×** int8 — but this is a footprint
  change; the allocation figure is the one that transfers across machines.

- **`ann.HNSW.Query` allocates 2 times instead of 19** (13.4 KB → 1.2 KB per
  query), and is **−27.1%** faster on a 5k×64 index. The two search heaps grew by
  `append` from nil on every query; they are now pooled alongside the
  visited-set tracker that was already pooled. Results are unchanged. The time
  win is GC assist rather than the allocator — 12.3 KB of garbage per query at
  ~25k queries/s is ~300 MB/s, charged to the querying goroutine.

- **`ann.Load` allocates 8 times instead of 153,396** on a 50k-doc HNSW index
  (2.164 → 0.004 per doc). The graph and vectors are read into flat arenas and
  sub-sliced rather than allocated per doc and per node. No API change, no format
  change; at 1M docs this is >2.1 M allocations removed from one `Load`.

- **`ann.HNSW.MarshalBinary` allocates 2.25× less** — 131.0 MB → 58.2 MB for a
  58.2 MB blob. Its capacity estimate budgeted 8 bytes of graph header per node
  where a node with L layers needs 4+4L, so `append` doubled mid-write. Output
  bytes are unchanged.

- **`embed.SafetensorsFile.ReleaseTensors(names...)`** — drops the resident pages
  of tensors a loader has finished with, while the file stays open for the rest.
  Advisory and lossless: the mapping is read-only and file-backed, so a released
  page re-faults identical bytes; the cost of releasing too eagerly is a fault,
  never wrong data. A no-op on heap-backed files and off Linux.

### Changed

- **`encoder.LoadWeightsQ8` peaks at 3.0× less memory on Linux** (lens §4.5):
  **727.6 → 242.3 MiB peak RSS** on a 521.6 MiB F32 checkpoint, to produce the
  same 199.5 MiB model, at **+0.10%** load time (min-of-10 — inside the drift
  floor).

  **Scope: Linux-only, confirmed by measurement on both boxes.** The mechanism is
  `madvise(MADV_DONTNEED)`, which macOS does not honour for a read-only file-backed
  mapping — `apple-m1pro` measures **726.2 MiB**, i.e. the unreleased figure, no win at
  all. The pages there are clean and file-backed, so the OS still reclaims them under
  pressure and nothing OOMs; it is the peak-RSS *number* that is a Linux artifact. Do
  not quote 3.00× as a laptop figure. (This is an OS-mediated RSS number — the class
  that does not transfer between operating systems, measuring-performance §1.35 — not a
  CPU or allocation figure.)

  Quantizing reads every f32 weight, so the whole mapping used to stay resident
  until `Close()` at the end. Each tensor's pages are now released as soon as it
  has been quantized, which bounds the resident f32 set at one layer instead of
  twelve. The model bytes are unchanged.

  Peak *heap* was never the problem and does not move: it is 199.5 MiB before and
  after, exactly its steady state. This is a resident-set fix, so it matters under
  a hard memory cap (containers, cgroups) and is invisible to `B/op`.

- **`fuse.RRF` / `fuse.RSF` are 4.8–5.4× faster** (perf campaign A5): 46.4 → 8.7 µs
  at k=50, geomean 5.36× across k=10…1000, allocations 22 → 4. On a hybrid
  retrieval query that is **−20%** end to end, since RRF was 23.3% of it.

  Output is unchanged — same keys, same scores, same order — gated against a
  reference implementation of the previous algorithm on tie-heavy inputs. The
  win is mostly not the map presizing: first-appearance order used to live in a
  second map consulted from the sort comparator, i.e. O(n log n) map lookups, and
  now lives in the result slice's own positions.

  **Scope:** `fuse` is O(shortlist), not O(corpus). This is a
  small-to-medium-corpus finding — at n=1M it is under 0.1% of a query, and
  behind a reranker the whole retrieval stack is a thousandth of one.

- **`bm25.Index.TopK` now uses WAND dynamic pruning** (perf campaign item 39)
  for `k >= 0`: documents whose per-term upper bounds cannot beat the current
  k-th best score are skipped instead of scored. **3.88× on a mixed-selectivity
  query** (one common term with two rare ones, 46.0 → 11.9 µs at 200k
  documents), geomean −27.9%.

  Results are **exact and bit-identical** — same documents, same scores, same
  order — not approximate: pruning changes what is computed, never what is
  selected. It declines, falling back to the exhaustive scan, for `k < 0`, for
  negative `K1`/`B` (which would invalidate the bound), and for queries longer
  than 8 distinct terms, where the pivot loop's per-term cost overtakes the
  scan.

  Two shapes are slightly slower: a query of three equally-common terms (+7.8%,
  nothing to skip, every document is a genuine candidate) and a query of three
  rare terms (+11.2% of a 1 µs query, fixed setup cost).

- **The `regex` chunker is 1.68× faster on Go source, 1.76× on a repository
  index run** (lens scan §3.1 + §3.2). Two changes: `scanDepth`'s per-byte
  closure became a scalar compare and its `hasPrefixAt` calls are gated on a
  first-byte test, and definition/skip/attach patterns are prescreened by the
  literal prefix a match must begin with, skipping the regexp engine for lines
  that cannot match. Chunk output is unchanged; the prescreen is gated over 5.9 M
  (pattern, line) pairs across every rule and every `.go` file in the repository.

- **`bm25.Build` is 1.27–1.30× faster** (lens scan §3.7): one map from term to a
  `[]termEntry` index, where there were three (postings, document frequency, and
  the WAND bound's extrema). `m[k] = append(m[k], v)` is a mapaccess plus a
  mapassign — two hashes of the same key — and the other two maps added three
  more; that was five hashes per (document, term). The per-term extrema are now
  tracked as `Build` goes, which also removes the second pass over every posting
  list that used to compute them. Index contents are unchanged, gated against an
  independent recount of every term's postings, frequency and extrema.

- **`sparse.Index.Query` and `Scores` are 1.40–8.47× faster** — `1.70×` on the
  30-term SPLADE shape. The touched-set ordering was a full `slices.Sort`,
  O(T log T), which on a 30-term query touching ~9,200 documents cost more than
  scoring all of its postings. It is now a merge of the per-term ascending runs,
  O(T log Q). `bm25` made this change in perf campaign item 44 and this package
  was left behind; item 39's benchmarks — the first this package has had — put
  it back in view. Output is unchanged, gated against a dense scan on tied
  scores.

- **`ann.Flat.Query`/`QueryFilter` now shard the scan across cores** (perf
  campaign item 16): 1.73–2.26× depending on index size (`nvidia-rtx2070s`, 8C/16T —
  the speedup scales with core count), and −42% on the filtered path. Results are
  unchanged — still the k highest by score with ties
  broken by ascending index, identical to a serial scan, gated on
  adversarial all-ties inputs and shard-width invariance.

  **Contract note (behavioural, not a signature change):** `QueryFilter`'s `keep`
  must now be a **pure predicate that is safe for concurrent use**. It is called
  from several goroutines, and because each shard keeps its own running top-k
  threshold, the *set* of ids it is asked about and their order differ from a
  serial scan. A read-only live-set lookup — the intended use — is unaffected; a
  closure that counts calls or memoizes into shared state is not. The same
  requirement is now documented on `FlatI8.QueryFilter` and `HNSW.QueryFilter`,
  which still apply `keep` serially, so one filter works with every index.

### Added — native-GPU (Phases 1b–4)

- **Native-Metal SigLIP resident encoder (`gpu` + `gpu/visionmetal`, native-GPU
  Phase 3, Apple).** The Metal mirror of the CUDA ViT: the 8-kernel encoder set in
  MSL (`gpu/metal_vit.go` — quantized/f32 GEMM, LayerNorm, tanh-GELU, bidirectional
  MHA, per-row int8 quant, the two adds) plus `gpu/visionmetal`, a
  `vision.ResidentEncoder` registered via `vision.RegisterResident`
  (`Encoder.EnableResident()` routes Forward to the GPU). Verified on Apple M1 Pro:
  cosine **1.000000000** vs the CPU tower, worst abs Δ 6.71e-07, each kernel also
  gated individually. MSL has no `double`, so the reductions use f32 pairwise
  (tree) sums and the ViT library is compiled fast-math-off (new
  `Device.CompileLibraryPrecise`) for exact divides — enough to match the double
  CUDA result. Adds `Device.NewViT`/`ViT` and `Queue.Run1DTG` to the Metal device
  layer. Device tests are hand-run; the default build stays pure-Go.

- **`aikit/gpu` CUDA API extended to fit a tuned kernel set (`gpu/v0.3.0`).** `v0.2.0`'s
  dispatch was buffers-only on derived 1-D geometry, which the ANN proving kernels need and
  a tuned decode path cannot express. Adds, all in `cuda.go` (`//go:build linux`):
  `gpu.KernelArg` with `Arg(Buffer)` / `ArgValue[T](v)` so scalars pass **by value**
  positionally between buffer args; `gpu.LaunchConfig` with `Grid1D` / `GridOne` helpers for
  hand-picked geometry including **dynamic shared memory**; `Queue.Launch` (enqueue, no sync)
  plus `Queue.Sync` for the launch-many-then-sync-at-a-boundary model; `gpu.HostBuffer[T]`
  with `NewHostBuffer` / `ReadToHost` for **pinned** host readback; and generic buffer verbs
  `NewBufferOf` / `NewBufferLenOf` / `Upload` / `Download` covering every scalar element type.
  Together these let a consumer express a whole decode loop importing **only** `aikit/gpu` —
  no `gocudrv` type appears in any signature. `Run1D` / `Run1DBatch` / `Encoder` are unchanged
  and now built on the same machinery; the darwin surface is untouched.
- **CUDA device layer + GPU-scored ANN on NVIDIA (native-GPU Phase 1b).** The Linux
  mirror of the shipped Metal work, so the substrate is now two-platform. `gpu/cuda.go`
  (`//go:build linux`) presents the same `Device`/`Buffer`/`Queue`/`Pipeline`/`Encoder`
  vocabulary as `gpu/metal.go` over `gocudrv` (cgo-free, dlopen'd libcuda); the new
  `gpu/anncuda` nested module registers the CUDA `ann.Backend` with `gemv_w8a8` /
  `gemm_w8a8` kernels (PTX, built by `gpu/build_ptx.sh` via NVRTC, so the runtime needs
  no CUDA toolkit). Verified on an RTX 2070 SUPER: GPU top-k ≡ CPU `linalg.MatmulBTW8A8`
  top-k for both the single-query GEMV and the batched GEMM, worst score Δ `0.000e+00`
  (the int8 dot is exact integer arithmetic). Device-only and hand-run; `gocudrv` is
  confined to the `gpu` module under `//go:build linux`, so the root module's
  one-dependency-tier invariant and the darwin/default builds are untouched.
- **`ann.FlatI8.QueryBatch(queries, k)` + GPU batched int8 GEMM (native-GPU Phase 2).**
  Scores a whole batch of queries against the corpus in one dispatch when the index
  is GPU-enabled (`ann.I8BatchIndex`, implemented by the Metal backend) — the batched
  GEMM that is the GPU's sweet spot — and degrades to per-query scoring otherwise.
  Verified on M1 Pro: batch GPU top-k ≡ CPU per-query top-k, bit-identical. Also fixes
  an intermittent `NSAutoreleasePool`-drain-on-the-wrong-thread SIGSEGV in the Metal
  backend by pinning the OS thread across each dispatch.

## [1.12.0] — 2026-07-27

The native-GPU + coverage-completion release. On top of 1.11.0's embedder coverage,
this cycle adds a **cgo-free native-GPU compute substrate aikit owns** (Metal today,
the GPU analogue of `linalg`) with GPU-scored ANN as its first consumer; takes the
certified embedder set from **eight to fourteen** — including two that needed new
primitives (a byte-level BPE tokenizer and a GTE RoPE/GeGLU forward); adds **MXFP4**
GGUF dequant (gpt-oss); and folds in a full engineering-audit remediation — 13
correctness fixes (silent-wrong pooling, dropped attention biases, three data races,
determinism, div-by-zero guards) and a broad allocation/kernel performance pass, each
bit-identical or parity-gated.

Minor, not patch: new exported API (`encoder.LoadGTE`/`GTE`, `ann.Backend` + friends,
the `gpu` module, `MatryoshkaFloor` rows), no breaking changes. The behavior changes
either fix latent bugs or **widen** acceptance, so they are additive from a caller's
perspective. The default build stays pure-Go CPU with the same one dependency-tier.

### Added

- **Native-GPU device substrate (`gpu`, new Experimental darwin module) + GPU-scored
  `FlatI8`.** A cgo-free Metal device layer (Device/Buffer/Queue/Pipeline/Encoder +
  runtime MSL compiler, via `ebitengine/purego`, `CGO_ENABLED=0`) that aikit owns —
  the GPU analogue of `linalg`. `gpu/annmetal` registers an `ann.Backend` (the same
  inversion `encoder`/`vision` use, so core `ann` never imports it) that scores an
  int8 `FlatI8` corpus GEMV on the GPU; `FlatI8.EnableGPU()` opts in. Verified on
  Apple M1 Pro: GPU top-k ≡ CPU `linalg.MatmulBTW8A8` top-k, bit-identical (the int8
  dot is exact integer arithmetic). Device tests are hand-run (no GPU CI); the
  default build and the core dependency invariant are unchanged (separate module,
  `purego` never enters the root). Native-GPU Phase 1; CUDA + the tuned-kernel lift
  are Phase 1b.
- **MXFP4 (ggml type 39) GGUF dequant (`embed`).** OCP Microscaling FP4 — the
  32-element block (e8m0 scale + 16 e2m1 nibble-pairs) — unlocking gpt-oss weights.
  Hand-derived against `gguf/quants.py` and pinned (`embed/gguf.go`,
  `embed/gguf_mxfp4_test.go`).

- **GTE encoder + `encoder.LoadGTE` (`encoder`).** A pure-Go forward for the GTE
  architecture (Alibaba gte-multilingual-base): post-norm, RoPE positions, a
  packed qkv projection, and a gated-GELU (GeGLU) MLP. Certifies
  `Snowflake/snowflake-arctic-embed-m-v2.0` at cosine 1.000000 (worst hidden maxΔ
  7.8e-06), Matryoshka to 256. `encoder/gte.go`, `scripts/pin_gte.py`.
- **Byte-level BPE tokenizer (`embed`).** The GPT-2 / RoBERTa tokenizer — byte
  map, the GPT-2 pre-tokenizer (with a hand-rolled replacement for the
  `\s+(?!\S)` lookahead RE2 can't express), ranked-merge BPE, and
  RobertaProcessing specials — dispatched like the Unigram backend when
  `tokenizer.json` is `model.type: "BPE"`. Reproduces HF id-for-id; unlocks the
  RoBERTa family end-to-end. `embed/tokenize_bpe.go`.
- **`ibm-granite/granite-embedding-125m-english` certified (`encoder`).** RoBERTa
  (pad+1 offset, CLS) on the existing `LoadBERT` forward, with the new byte-level
  BPE tokenizer. `TestGranite_parity` + `TestGranite_encodeEndToEnd`.
- **`encoder.MatryoshkaFloor("Snowflake/snowflake-arctic-embed-m-v2.0")` → 256.**
- **Four more certified embedders (`encoder`), taking the set from eight to
  twelve** — all BERT-family coverage breadth on the existing architectures, no
  new forward: `BAAI/bge-large-en-v1.5` and `mixedbread-ai/mxbai-embed-large-v1`
  (1024-dim CLS-BERT), `Snowflake/snowflake-arctic-embed-m` (768-dim CLS-BERT),
  and `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (BERT-shaped
  with the XLM-R Unigram vocab + mean pooling). Each is certified against its
  sentence-transformers reference at cosine 1.000000 with mean↔CLS break-it-first
  (`encoder/coverage_bert_test.go`, `scripts/pin_coverage.py`); the checkpoints
  are gitignored so the gates skip in CI.
- **`encoder.MatryoshkaFloor("mixedbread-ai/mxbai-embed-large-v1")` → 512.** mxbai
  is Matryoshka-trained; the floor is measured by `TestEmbedderCoverage_matryoshka`,
  not asserted.

### Fixed

Remediation of the 2026-07-25 engineering audit (`docs/internal/archive/AUDIT-2026-07-25.md`,
24 findings). Each fix ships with a regression test and a break-it-first check.

- **`encoder`: silent-wrong pooling and dropped biases.** `LoadWeights` now reads
  the declared pooling mode instead of always assuming CLS (#1); the batch and Q8
  attention paths no longer drop the qkv/out_proj biases a bias-carrying checkpoint
  needs (#3); `Load` takes the mmap loader rather than a full heap read (#2).
- **Data races.** `chunk.Register` guards the chunker registry against a concurrent
  map write (#17); `FlatI8.PageStats` locks the pager it shares with `Query` (#9).
  Both are `-race` clean.
- **Determinism.** `sparse` sums scores in a fixed order (was map-iteration-order
  dependent) (#16); `topk` evicts the latest tied minimum rather than an arbitrary
  one, so ties break by index (#6).
- **Robustness / crashes.** `vision` rejects zero-patch grids instead of dividing by
  zero and guards a zero pixel-std (#4, #23); the `markdown` chunker collapses
  frontmatter/fence blocks correctly and drops the quadratic they triggered (#7, #8,
  #15); the `regex` chunker attaches a block at line 0 correctly (#22).

### Performance

Allocation and kernel wins across the decode/index hot paths, each proven
bit-identical or parity-gated (float32-bits / checksum pins, or the certified cosine
suites).

- **`vision`** scratch allocated once per `Forward` (23.2 → 2.3 MB/op) and a
  `linalg.Workspace` threaded through the SigLIP projections (int8 5.87 → 2.42 MB/op)
  (#5, #12).
- **`encoder`** MoE `W2` projection SIMD-ified via a load-time transpose + the
  register-blocked kernel (~3.5× the scalar loop) and `moeMLP` arena-allocated (0
  allocs/op) (#10).
- **`embed`** allocation-free `wordPiece` probe via a pooled buffer (3.5×) and a
  fused `StaticModel.encodeIDs` pooling pass (#11, #18).
- **`ann`/`linalg`/`bm25`** — paged-`FlatI8` reuses one `Workspace` across blocks,
  weight-only Q8/Q4 matmuls gained `*Into` `Workspace` variants, `hnsw` candidate
  sorts moved to `slices.SortFunc`, and `bm25.Build` reuses one tf map across
  documents (#13, #14, #24, #20).

### Changed

- **`embed.L2Normalize` is the single canonical L2-normalize.** The three divergent
  copies (with different degenerate-vector behavior) are unified onto it; the encoder
  embedders route through it. Scale-invariant, so certified cosines are unaffected
  (#21).
- **`encoder.EncodeBatch` deduplicated**, and `ModelQ8` gained `Close()` so both
  `Model` and `ModelQ8` satisfy `io.Closer` (not added to the Hard-tier `Encoder`
  interface, which would break it) (#19).

## [1.11.0] — 2026-07-22

The embedder-coverage release. 1.10.x hardened what was already here; this adds
capability: a pure-Go SentencePiece/Unigram tokenizer, a mixture-of-experts FFN,
declared pooling and explicit BERT loader variants — and on top of those, **six
newly certified embedders**, taking the certified set from two to eight. Coverage
is now a generated table checked against the real checkpoints rather than a
claim, and the one property a serve layer cannot safely guess — whether a model's
vectors may be truncated — is exported rather than documented.

Minor, not patch: new exported API and new capabilities, no breaking changes. The
behavior changes below all **widen** acceptance (things that used to fail now
succeed), so they are additive from a caller's perspective.

### Added

- **Pure-Go SentencePiece/Unigram tokenizer (`embed`).** The Viterbi-decoded
  Unigram path plus its normalizer/pre-tokenizer, which is what unlocks the
  XLM-RoBERTa family end-to-end (`embed/tokenize_unigram.go`). No cgo, no
  sentencepiece dependency.
- **Mixture-of-experts FFN (`encoder`).** Top-2-of-8 routing on alternating
  layers, certifying `nomic-ai/nomic-embed-text-v2-moe`.
- **`encoder.MatryoshkaFloor(model) (min int, ok bool)`.** The smallest width a
  model's embeddings may be truncated to, `ok=false` when it was not trained with
  Matryoshka Representation Learning — and for unknown models, deliberately.
  Slicing a non-MRL embedding returns a unit-length, entirely plausible vector
  that simply retrieves worse; `TestEmbedderCoverage_matryoshka` measures it
  (multilingual-e5-base 1.00 → 0.80 pair recall at a quarter width, while genuine
  MRL models hold their floor). Only two of the eight certified models qualify.
  Existed as documentation and a test-only registry before; nothing downstream
  could consult it.
- **Six newly certified embedders**, each with a hidden-state gate and a
  break-it-first check: `BAAI/bge-small-en-v1.5`, `nomic-ai/nomic-embed-text-v1.5`,
  `FacebookAI/xlm-roberta-base` (forward-only; bare LM),
  `intfloat/multilingual-e5-base`, `BAAI/bge-m3`,
  `nomic-ai/nomic-embed-text-v2-moe`.
- **Generated `docs/embedder-coverage.md`.** Built from the registry in
  `encoder/coverage_test.go`, whose pooling/dimension claims are read back from
  the real checkpoints when present, with a freshness gate so the table cannot
  drift from the code.
- **Declared pooling as a per-model property** (BERT and Nomic loaders), read
  from `1_Pooling/config.json` instead of assumed — the difference between CLS
  and mean pooling is silent and total.
- **Explicit BERT loader variants:** position-id offset (XLM-R's pad+1) and
  optional `token_type` embeddings.

### Changed

Each of these accepts input that previously failed; none removes or narrows
behavior:

- **`LoadBERT` no longer hard-fails on an unparseable tokenizer.** A model whose
  weights load fine but whose tokenizer this build cannot read is now usable
  forward-only (best-effort), which is what certifying bare `xlm-roberta-base`
  requires.
- **`embed.LoadTokenizer` accepts Unigram**, not only WordPiece.
- **`(*encoder.Config).ValidateAssumptions` accepts configs it used to reject**,
  as the loader variants above made those configurations legitimate.
- **`(*embed.Tokenizer).EncodeWithSpecials` reads the tokenizer's post-processor
  template** instead of hardcoding `[CLS]`/`[SEP]`, so models with different
  special-token conventions wrap correctly.

### Removed

- `CODE_REVIEW.md` — every second-pass item shipped in 1.10.1.

## [1.10.1] — 2026-07-20

A follow-up to 1.10.0's security review: a second pass verified each applied fix
for completeness and found that several had landed at the site the first review
named but not at its structurally identical siblings — reintroducing the exact
classes they closed — plus one genuine regression the 1.10.0 dependency bump
carried in silently. **Pin this over 1.10.0.** All fixes; no API change.

### Fixed

- **treesitter parse-timeout guard, broken by the 1.10.0 `gotreesitter`
  0.20→0.40 bump (`chunk/treesitter`).** 0.20's `pool.Parse` returned an ERROR on
  timeout; 0.40 preserves tree-sitter's native partial-tree behavior — it returns
  a TRUNCATED tree with a NIL error and `tree.ParseStoppedEarly() == true`. The
  chunker only checked `if err != nil`, so on a pathological/slow file the
  runaway-parse guard silently stopped firing: instead of falling back to the
  line chunker it chunked a partial AST (degraded boundaries for the unparsed
  tail; the `parseErr` stat never incremented, so the degradation was invisible).
  Now also checks `ParseStoppedEarly()` and falls back, restoring the pre-bump
  contract. Regression-tested against the 0.40 timeout semantics.
- **Uncatchable worker-goroutine panics reintroduced in two matmul entries
  (`linalg`).** The 1.10.0 M2 fix moved shape validation before the parallel
  fan-out so a bad shape panics recoverably on the caller's goroutine — but
  `MatmulBTW8A8Batch` and `MatmulBTAcc64` (+ its Workspace twin) were left
  without it, so a short operand still faulted inside a worker (uncatchable even
  with `recover()`). Both now validate before the fan-out; a grep-checklist
  confirms all nine fan-out matmul entries are covered.
- **OOB-token crash still live in the batched embed-gather paths (`encoder`).**
  1.10.0 replaced the `id = 100` out-of-range fallback with `id = 0` (100 panics
  on any vocab ≤ 100, e.g. the repo's own `vocab_size:4` fixtures) — but only in
  the two single-sequence gathers; `forwardBatch` (the primary EncodeBatch path),
  the Q8 batch, and the token-probe path still used 100. All five now route
  through one shared `clampTokenID` helper so the fallback can't drift again.
- **Qwen2.5-VL tower didn't reach the H7/H8 parity bar (`vision`).**
  `patch_embed.proj.weight` is now shape-checked (5-D Conv3d) like every other
  tensor; `validate()` now rejects a head_dim not divisible by 4 (rotary ÷0), an
  unsupported `hidden_act` (the tower hardcodes SiLU), and a non-positive
  `temporal_patch_size` (→ zero-wide patch embedding).
- **safetensors mmap use-after-unmap on the bare `Tensor` accessors (`embed`).**
  The 1.10.0 H6 KeepAlive fix covered `TensorF32`/`RowDequantizer` but not the
  direct per-`Tensor` decoders (`Float32s`/…/`BFloat16sToF32`/`Float16sToF32`),
  which could be `munmap`'d mid-read → SIGSEGV. `Tensor` now carries an `owner`
  back-pointer and each accessor `runtime.KeepAlive`s it across the read.
- **HNSW `Load` trusted the serialized `mL` (`ann`).** A crafted blob with
  `mL = +Inf` (or `m = 1`) passed every check, then `Add`-after-load overflowed
  `randomLevel` and panicked. `Load` now clamps `m ≥ 2` and recomputes
  `mL = 1/ln(m)` (round-trip-stable), ignoring the stored value.
- **Robustness minors.** `BERT.Embed` truncates `len(ids)` to the position table
  (an unbounded id gather panicked); `Tensor.Elements()` overflow-guards its
  shape product; `MatmulBTInto` validates `a`/`b` (not just `dst`); the WordPiece
  `max_input_chars_per_word` guards a negative value (would emit all-`[UNK]`); and
  a handful of stale doc comments (`madvise_darwin` "Linux/BSD" → "Linux-only",
  a non-existent `Config.Heuristic`, a stale cAST comment) were corrected.

### Changed

- A dozen local, unexported variable renames for clarity (e.g. bert.go's `hd`
  head-index → `headIdx`, matching the head-dim convention everywhere else;
  `gguf` block-size-vs-index vocabulary; the Qwen spatial-merge interleave
  coords). Purely syntactic — no behavior change.

## [1.10.0] — 2026-07-18

A hardening + maintenance release. The centerpiece is a security-focused code
review swept across the untrusted-input boundary — aikit is the parser layer the
ecosystem routes every hostile GGUF/safetensors byte and every persisted index
through, and the clamp/validation discipline the GGUF byte cursor already had was
not uniform across its siblings. Alongside the fixes: two additive API surfaces,
several allocation/throughput wins, arm64 CI, and a toolchain/dependency refresh.
No Hard-tier API breakage — everything here is additive or behavioral, and the
changed kernels stay bit-identical (pinned by the exact-equality parity gates).

### Added

- **`linalg.MatmulBTW4A8Into(ws, …)` — zero-alloc int4 decode matmul.** The
  W4A8 (int4-weight × int8-activation) decode path had no Workspace variant, so
  it allocated the quantized-activation scratch (`make([]int8, M*K)` +
  `make([]float32, M)`) every call — GC pressure per projection per layer per
  token. The Into form quantizes once into the Workspace's reusable buffers
  (0 allocs/op in steady state, M=1 K2048×N2048), the int4 equivalent of the
  existing `MatmulBTW8A8Into`. Bit-identical to `MatmulBTW4A8`.
- **`Close()` on `Model`, `BERT`, `CrossEncoder`, `SPLADE` (`encoder`).** The
  f32 text models retained their mmapped safetensors for life — the only
  deterministic unmap was an internal call the tests reached into, so a
  long-running server swapping models kept ~547 MB mappings alive until a GC
  finalizer ran. `Close()` releases eagerly; idempotent, no-op for a heap-loaded
  model.
- **arm64 CI job.** The matrix was amd64-only, so the NEON f32/i8/SDOT/W4A8 asm,
  the `Dot2x8` pair path, `packedFill`, `detectDotProd`, and the exact-equality
  M-/width-invariance / packed-path bit-identity gates ran only their trivial
  amd64 legs — an arm64-only regression could ship green on the primary
  deployment arch. A native `ubuntu-24.04-arm` job now runs build/vet/-race +
  the `aikit_checks` contract build on real hardware.
- **staticcheck in CI (golangci-lint).** errcheck + govet + ineffassign +
  staticcheck + unused, mirroring ken's conservative config (the packages that
  moved between the repos now report identically). First run: 54 findings → 0.

### Changed

- **BERT attention runs through the pooled scratch arena (`encoder`).** The
  BERT forward (and SPLADE / CrossEncoder, which route through it) allocated
  `qH`/`kH`/`vHT` + an L² scores buffer per (layer, head) and Q/K/V/ctx/… per
  layer via the allocating `matmulBT` — ~432 small mallocs per single-sequence
  forward, and single-threaded (`matmulBT` never consults `wantParallelMatmul`).
  Routed through the same per-goroutine scratch arena the f32 Nomic path uses,
  plus `matmulBTInto` (which parallelizes a lone forward). **432 → 3 allocs/op**;
  bit-identical (the parity gates stay green).
- **`MatmulBTQ8` widens each weight row once (`linalg`).** The row-outer nest
  re-widened every int8 weight row to f32 M times (the O(K) widen dominates the
  vectorized dot at prefill). Swapped to column-outer, widening once per row and
  reusing it across the M activation rows — bit-identical, matching
  `MatmulBTQ4`/`w8a8Span`.
- **O(N) chunk line numbering (`chunk/treesitter`, `chunk/markdown`).** Both
  converted a span/chunk byte offset to a line number by counting newlines from
  byte 0 every call — O(N²/chunkSize), tens of seconds on a multi-MB generated
  file, dwarfing the 1 s parse timeout. Now a one-time newline index (treesitter)
  / index arithmetic (markdown); byte-identical line numbers.
- **`DotI8` rejects unequal lengths.** The exported int8 dot documented
  `len(a)==len(b)` but enforced nothing — a short `b` read past its allocation on
  the SIMD path (arch-dependent garbage/fault) and bounds-panicked on the scalar
  tail. Now panics on mismatch (matching `dotF32`).
- **Documentation contracts corrected.** The `Dot4x4`/`Dot8x4` godoc described a
  sums lane layout the arm64 kernel doesn't produce (portable contract is
  "horizontal-sum each 4-lane block"); the `Chunker` byte-fidelity invariant now
  carves out the `line` chunker's deliberate overlapping-window exception (used
  by every fallback); `linalg`'s "bit-identical to the serial scalar reference"
  was scoped to "a serial run of the same kernel".
- **Toolchain + dependencies.** Go directive `1.26.3 → 1.26.5` across all
  modules; `golang.org/x/text 0.37.0 → 0.40.0`, `golang.org/x/sys 0.45.0 →
  0.47.0`; `go fix` modernizers (range-over-int, `min`/`max` builtins,
  `strings.SplitSeq`). The quarantined `chunk/treesitter` submodule bumps
  `gotreesitter 0.20.2 → 0.40.0` — its byte-exact chunk boundaries are
  best-effort (ADR-010), so some may shift; byte-fidelity + AST-meaningful
  boundaries are gated and hold. Core stays cgo-free, dependency-light (x/text
  only on Linux).

### Fixed

- **HNSW `Config{M:1}` panic (`ann`).** `M=1` set `mL = 1/ln(1) = +Inf`, so
  `randomLevel` overflowed and `Add` panicked on the first insert. Clamp `M ≥ 2`.
- **regex chunker line-continuation depth bug (`chunk/regex`).** A `\` followed
  by a newline (a legal JS/TS/Rust continuation) made the byte-skip jump a line
  start that the `== pos` bookkeeping missed, freezing every later line's depth
  at 0 for the rest of the file — nested definitions read as top-level
  boundaries. Byte-fidelity was unaffected; boundary quality degraded. Fixed with
  `<=`.
- **Vision loaders panicked on mismatched checkpoints (`vision`).** Both towers
  read every tensor with no expected shape and had no config validation, so a
  wrong-shaped projection panicked inside `QuantizeRowsInt8`/`MatmulBT` and an
  absent `patch_size`/`num_heads` divided by zero. Now shape-checked (like the
  text encoder) and config-validated at load.
- **BERT id/seq bounds, OOB-token fallback (`encoder`).** `max_seq_length` is
  clamped to the position capacity; the embedding gather range-checks id/segment;
  the OOB-token fallback substitutes row 0 (the old fallback to id 100 panicked
  on the repo's own `vocab_size:4` fixtures). Q8 forward + batch now honor
  `Cfg.pooling` (was hardcoded CLS). `ValidateAssumptions` rejects
  `scale_attn_weights=false` and an odd head dim. Cross-encoder pair truncation
  uses `longest_first` (a long query no longer starves the document to zero
  tokens); load rejects a degenerate classifier / a tokenizer without
  `[CLS]`/`[SEP]`.
- **Qwen per-image grid divisibility (`vision`).** `forwardViT` validated only
  the global `n_patches % merge²`, not per-image h/w — a grid like `{1,3,4}` with
  merge 2 passed but indexed the window reorder out of bounds. Validated per grid
  entry.
- **top-K NaN handling (`topk`).** At capacity a NaN score slipped past the
  `score <= min` guard (every NaN comparison is false), evicting the true minimum
  and poisoning the ordering. NaN is now rejected in `Push`.
- **GGUF/safetensors parser robustness (`embed`).** The dim-overflow bound
  falsely rejected legitimate dense Q2_K/IQ2_S tensors (widened 2×→4× the data
  section); map-prealloc hints are bounded by the minimum entry size + a cap (a
  hostile count no longer drives a multi-GB prealloc); `Dims` rejects an
  overflowing untrusted dim; array-length / unknown-type / tensor-dim / shard-
  index errors now wrap `ErrFormat` consistently.

### Security

The untrusted-input boundary — hardening reachable from crafted (or, for the
mmap-lifetime and vision cases, merely mismatched) model files and persisted
indexes. None fired on well-formed input, which is why the parity/fuzz gates
stayed green.

- **safetensors sharded load: path traversal (`embed`).** Shard filenames came
  straight from the (untrusted) index JSON's `weight_map` and were joined to the
  index directory, so `{"w":"../../../etc/passwd"}` (or an absolute/UNC path)
  mmap'd and parsed a file outside the bundle — a zip-slip-style arbitrary read.
  Non-plain filenames are now rejected as `ErrFormat`.
- **safetensors header: shape × dtype not cross-validated (`embed`).** Only the
  byte-offset range was checked, so a header pairing a giant shape with a
  1-element byte range parsed and then panicked at inference when a caller indexed
  by shape (violating the never-panic parse contract). Now requires
  overflow-safe `∏shape · dtypeSize == byteRange`.
- **safetensors typed accessors: no alignment check (`embed`).** The `unsafe`
  reinterpret cast (`Float32s`/`Float64s`/`Int64s`/`Int32s`) assumed element
  alignment the format doesn't guarantee — a misaligned conversion is an
  unrecoverable `-race`/checkptr throw and a SIGBUS on strict-alignment ports. Now
  takes the zero-copy view only when aligned, else a byte-copy into an aligned
  slice.
- **GGUF metadata: unbounded array-of-array recursion (`embed`).** Nesting depth
  was ~input/12, so a crafted file drove millions of frames past Go's goroutine-
  stack limit — an unrecoverable abort `recover()` can't catch. Capped at 128.
- **HNSW load: missing product allocation guard (`ann`).** The f32 vector branch
  clamped `ndocs`/`dim` individually but not their product (the int8 branch
  already did), so a ~1 MB header could attempt ~250 GB of allocations. Guarded.
- **mmap lifetime: use-after-unmap (`embed`, `ann`).** Three zero-copy accessors
  (GGUF `RowDequantizer`, safetensors `TensorF32` widening, `FlatI8.query`)
  aliased an mmap region whose finalizer could `munmap` it mid-read → SIGSEGV.
  Added `runtime.KeepAlive` backstops.
- **Unrecoverable matmul panics (`linalg`).** Above the parallel threshold a
  shape-violation panic fired on a worker goroutine — uncatchable even by a
  caller's `recover()`, so a mismatched checkpoint could hard-kill the process.
  Shape validation now runs before the fan-out (recoverable, caller-side), and
  the `Wrap*`/`Quantize*` constructors reject negative dims / overflow.

## [1.9.0] — 2026-06-17

A weight-memory substrate (mmap + `madvise` + a span-residency cache) lifted into a
new leaf package, plus the payoff it unlocks: an int8 ANN index that can be queried
larger than RAM. The mechanism is the one goinfer proved demand-paging a 35B-A3B
MoE's experts; only the generic, model-free core moves here. All new surface is
**Experimental** (outside the 1.0 guarantee).

### Added

- **`mmap` — new leaf package: read-only mapping + residency control.** The
  read-only `MAP_PRIVATE` mapping primitive that `ann` and `embed` each kept a
  private byte-identical copy of (to avoid an `ann→embed` edge) now lives once, in a
  zero-dependency leaf both import:
  - `MapReadOnly` / `Unmap` — the mapping itself.
  - `Advise(span, willNeed)` — `MADV_WILLNEED` / `MADV_DONTNEED` residency hints.
    Firm cap on Linux; on darwin `WILLNEED` is an advisory prefetch and eviction is
    an OS-discretion no-op; best-effort no-op on the BSDs/Windows.
  - `SpanCache[K]` — a demand-signal-agnostic LRU of page-aligned spans bounded by a
    byte budget: `Add` registers a member's spans, `Touch` faults it in and releases
    the LRU tail to stay under budget. No model logic — the caller owns the demand
    signal. Gated by an eviction unit test and a model-free property test that a
    `MADV_DONTNEED`-released read-only mapping re-faults byte-identical.
  - `PageAlignedInterior`, `AvailableRAM`, `AutoBudget` helpers.

  Leaf invariant: stdlib-only, except `golang.org/x/sys/unix` on **darwin only**
  (the stdlib has no `madvise` wrapper there) — so it stays invisible to the core
  dependency invariant on Linux, and cgo-free everywhere. `!unix` keeps the existing
  heap-read fallback.
- **`linalg.WeightMat.MappedSpan(base, end)`.** Returns the page-aligned interior of
  a weight's int8/int4 backing bytes iff they alias the given mapping, else nil
  (f32/heap-backed → skip). The bridge from a `WeightMat` to `mmap.SpanCache`.
- **`ann.LoadFlatI8MmapPaged(path, budget)` — query an int8 index larger than RAM.**
  The int8 code block is split into blocks that page in and out of the mapping
  through `mmap.SpanCache` under `budget` (≤ 0 auto-selects ~half of available RAM);
  cold blocks re-fault from the read-only mapping. Per-block scoring is
  byte-identical to the resident whole-corpus scan (deterministic query quant +
  independent row dots), so paging changes residency only, never results — gated by
  a paged-equals-resident test that also asserts eviction count > 0. The default
  `LoadFlatI8Mmap` is unchanged (paging is opt-in). `FlatI8.PageStats()` exposes the
  cache's hit/miss/eviction counts. A paged index serializes concurrent `Query`
  calls (the pager is stateful) — the cap traded against cross-query parallelism.

### Changed

- **`ann` and `embed` now call the `mmap` leaf** instead of their local
  `mmapReadOnly`/`munmap` copies, which are deleted. Pure refactor — the existing
  `OpenSafetensorsMmap` / `OpenGGUFMmap` / `LoadFlatI8Mmap` behavior and tests are
  unchanged.

## [1.8.1] — 2026-06-15

Supersedes **1.8.0, which is retracted** — it was tagged before the release gate
passed (a missing CHANGELOG compare link) and before the GGUF parser hardening
below. 1.8.1 carries the same Qwen2.5-VL vision tower + arm64 W4A8 work as 1.8.0
plus the fix; pin this instead of 1.8.0.

### Fixed

- **GGUF metadata parser: nested-array allocation blowup (`embed`).** A hostile
  array-of-arrays where every level claims a count near the remaining input drove
  `make([]any, 0, n)` at each nesting level; since the nesting depth is itself
  ~input/12, total preallocation was O(input²) — a ~1 MB file parsed in ~700 ms,
  surfacing as a `FuzzParseGGUF` "context deadline exceeded" slow path. The eager
  array capacity is now bounded by a small constant (`append` still grows to the
  true element count), making allocation linear in the input (same ~1 MB file:
  ~700 ms → ~100 ms). Gated by `TestParseGGUF_nestedArrayBomb` (asserts bounded
  allocation). Parse output unchanged for valid files.

## [1.8.0] — 2026-06-14 [RETRACTED]

Retracted (see `retract` in go.mod): superseded by 1.8.1. The Qwen2.5-VL vision
tower and arm64 W4A8 changes below shipped unchanged in 1.8.1.

### Added

- **`vision.QwenVisionEncoder` — Qwen2.5-VL vision tower (second ViT family, dynamic
  resolution).** A pure-Go fp32 forward of the Qwen2.5-VL `.visual` submodule, added
  additively alongside the SigLIP `Encoder` (unchanged). Unlike SigLIP (fixed
  896×896 → 256 tokens, learned absolute pos, LayerNorm, gelu-tanh MLP), this is
  dynamic-resolution: `LoadQwenVisionEncoder(dir, quant)` +
  `Forward(pixelValues []float32, gridTHW [][3]int)` take pre-patchified
  `pixel_values [n_patches, patch_dim]` + per-image `(t,h,w)` grids (preprocessing
  lives upstream in goinfer) and return the merged image embeddings
  `[n_merged, out_hidden_size]` in original patch order. Implements the Qwen deltas:
  Conv3d patch embed (as a matmul), 2D rotary position embedding, RMSNorm,
  windowed + full attention (`fullatt_block_indexes` + `cu_seqlens`), a gated SiLU
  MLP, and the spatial-merge patch merger (erf-GELU). Reuses the `qmat` W8A8 wrapper
  for the projections (the patch-embed matmul stays f32). `ForwardViT` exposes the
  pre-merge hidden for stage-isolated parity. Gated by `TestQwenVisionEncoder_parity`
  (cosine ≥ 0.9999 on both the ViT pre-merge hidden and the merged features, fp32 —
  measured 1.0) vs the HF `Qwen2_5_VisionTransformerPretrainedModel` golden
  (`scripts/pin_qwen25vl_vision.py`, transformers 5.12). W8A8 quant of this tower and
  a resident-GPU path are follow-ons.

### Changed

- **arm64 W4A8 NEON now uses the in-register scale-fold kernel (`dotW4A8FoldSDOT`).**
  `dotW4A8` is wired to the fold path (mirroring the amd64 dispatch) and validated on
  an M1 Pro; the old per-group `dotW4A8GroupsSDOT` path is removed. The W4A8 matmul
  itself is ~1.33–1.43× faster on M1 (e.g. K2048×N2048 M=1: 250→175 µs), narrowing
  the W4A8/W8A8 gap from ~2.25× to ~1.5×. `MatmulBTW4A8` accuracy unchanged (relL2
  0.007–0.009); `TestW4A8_dotMatchesScalar` passes at 1e-5 vs scalar. amd64, W8A8,
  and f32 `MatmulBT` untouched.

## [1.7.3] — 2026-06-13

### Fixed

- **amd64 AVX2 `Dot8x4`/`Dot4x4` produced wrong results for odd `n4`** (= kSpan/4;
  e.g. K=13 → n4=3, K=300 → n4=75). The register-blocked kernels (`dotFMA4`/
  `dotFMA8` in `dot_amd64.s`) consume two 4-element groups per 256-bit YMM
  iteration; a trailing single group (n4 odd ⇒ n%8==4) was accumulated with an
  **XMM / VEX.128** FMA, which zero-extends and so **wiped the upper 128 bits** of
  each YMM accumulator — discarding the loop's lane-4..7 partials. The tail now
  loads the 4 a/b floats into zero-extended YMMs and FMAs in YMM form, preserving
  the upper lanes (the zero upper operand lanes contribute 0). **Latent since
  1.6.0** (the blocked-GEMM hoist): nothing routed odd-`n4` shapes through the
  blocked kernel until **1.7.2** removed `MatmulBT`'s small-shape threshold — so
  this is what makes 1.7.2's `MatmulBT` M-invariance actually correct on amd64.
  amd64+AVX2 only — arm64 NEON and the non-AVX2 scalar fallback were always
  correct (why every prior release and arm64 CI passed). It surfaced through
  `MatmulBT` and, transitively, the f32 *reference* of `MatmulBTQ4` / `MatmulBTW4A8`
  (whose quant kernels were never wrong — one root cause). The 1.7.2 threshold
  removal **stands** (fixed forward, not reverted). Gated by a new direct kernel
  regression test (`TestAVX2_blockedKernels_oddN4`, odd + even `n4` vs scalar) plus
  `TestMatmulBT_MConsistent`.

## [1.7.2] — 2026-06-12

### Changed

- **`linalg.MatmulBT` is now M-invariant** — its per-output f32 result no longer
  depends on `M`. Each output `dst[i,j]` is bit-identical whether a row is computed
  alone (M=1) or inside a batch (M>1). 1.6.0's blocked-GEMM hoist left a MAC-count
  threshold in `MatmulBT` that routed small matmuls to a **naive dot-per-output
  span** — a different f32 reduction order than the blocked kernel — so the same
  projection at M=1 vs M=K differed by the f32 reassociation (~1e-5). The threshold
  is **removed**: all `M` route through the one blocked-kernel order, so the
  per-output result is independent of `M` (and of the parallel fan-out width, which
  already shards 8-aligned). Measured bonus: the blocked kernel is **2–3.8× faster**
  than the naive span it replaces at small-M decode/attention shapes. Gated by
  `linalg.TestMatmulBT_MConsistent` (also pins `blockedFill`'s internal
  paired-vs-odd-row consistency); the invariant is documented on `MatmulBT`. The
  quantized kernels (`MatmulBTW4A8`/`Q8`/`W8A8*`) and the encoder (which routes
  through `MatmulBTInto`, always blocked) are untouched.

  **Correction (post-release):** this entry originally claimed the change "fixes
  same-model speculative-decoding parity (regressed since 1.6.0)" in a downstream
  consumer (goinfer). That was wrong. The speculative-parity failure was
  **consumer-side** — goinfer's dense attention computed QKᵀ/AV through two code
  paths that were not bit-identical — and was fixed there with f64 accumulation
  (`MatmulBTAcc64`, which aikit never touched). aikit's M-invariance is an
  independent property; it did **not** fix that bug, and removing the threshold
  *transiently* shifted goinfer's f32 attention numerics until goinfer moved that
  path onto the f64 kernel. The lesson, recorded: f32 `MatmulBT` is reassociation-
  sensitive — consumers needing cross-M / cross-path bit-exactness should use
  `MatmulBTAcc64` or the integer kernels, which is what goinfer now does.

## [1.7.1] — 2026-06-12

### Added

- **`linalg.WrapInt8` / `linalg.WrapInt4` — zero-copy constructors for
  already-quantized `WeightMat` weights (Experimental).** The inverse of the
  `Int8()`/`Int4()` accessors: they wrap caller-owned, pre-quantized slices (int8
  + per-row scales; or packed int4 nibbles + per-group scales + group size)
  **without copying or re-quantizing**, aliasing the caller's backing arrays the
  same way `WrapF32` does. This fills the gap that blocked the goinfer
  `decoder.weightMat` → `WeightMat` migration: 1.7.0 shipped only quantize-from-f32
  constructors (`QuantizeInt8`/`QuantizeInt4`), but the decoder's `.giw`
  deserialization reads weights already quantized and **zero-copy-aliases the int4
  nibbles straight off an mmap'd blob** — re-quantizing from f32 would have
  regressed both that fast load and its OS-page-cache residency. The wrap path
  preserves both. Shape-validated (panics on a mismatched length, like
  `QuantizeRowsInt8`). Additive.

## [1.7.0] — 2026-06-12

### Added

- **`vision` — a pure-Go SigLIP / ViT image encoder (Experimental).** aikit gains
  image embeddings: decode (stdlib `image/jpeg`+`png`) → preprocess (resize +
  normalize → `pixel_values`, with a pre-decode pixel-count guard against
  decompression bombs) → a pure-Go transformer forward (bidirectional MHA +
  gelu-tanh MLP, patch-embed conv as im2col+matmul) → `last_hidden_state`. The
  attention/FFN projections run f32 or int8 W8A8; parity is cosine vs the HF
  `SiglipVisionModel` golden (`scripts/pin_siglip_vision.py`) — **1.0 f32,
  ~0.9999 int8**. No cgo, no new external dependency (it's `embed`+`linalg`; the
  image codecs are stdlib). It exposes an import-free GPU-export seam
  (`GPUWeights`/`GPUMat`) and a `RegisterResident` inversion so goinfer's WebGPU
  backend attaches without the core importing it — the same seam pattern as
  `encoder.Backend`. **This makes aikit the only cgo-free image-embedding
  retrieval library** (image→image similarity and image-as-document indexing work
  day one). Additive — a new leaf package; nothing existing changes.

  The code moves in from goinfer's `vision` package (same author, MIT), verbatim
  and parity-preserving; goinfer deletes its copy and imports aikit's on the next
  pin bump. The Gemma-specific connector (the vision→LLM-token projector and the
  image-soft-token sentinels) stays in goinfer — aikit ships the encoder, not the
  multimodal glue. **Not yet present: a SigLIP text tower**, so true text↔image
  retrieval is a documented follow-up (Gemma drives the text side with its LLM,
  which aikit doesn't have); image→image and image-as-document need only the
  encoder shipped here.

- **`linalg.WeightMat` — a precision-hiding quantized-weight matrix (Experimental).**
  One type that holds an f32 / per-row-int8 / group-int4 weight behind a uniform
  `MatmulBT(a, dst, M)` (+ a `Workspace`-scoped variant honoring `SetThreshold`/
  `SetWorkers`), a `Row(i)` dequant for embedding lookup, and raw accessors
  (`Int8()`/`Int4()`/`F32()`) for GPU export, serialization, and a consumer's own
  kernel. It consolidates the weight-matrix wrapper that was open-coded **three
  times** — aikit `encoder.LayerWeightsQ8`, goinfer `decoder.weightMat`
  (f32/int8/int4-group/W8A8), goinfer `vision.qmat` (f32/W8A8). It hides **storage
  only** — precision, scales, dispatch; model *policy* (which table gets which
  precision, int4 group size, GPU-backend routing) stays with the consumer.
  Dispatch reuses the existing `linalg` kernels — **no new asm**; outputs are
  bit-identical to each consumer's prior kernel call. Additive.

### Changed

- **`encoder` int8 (Q8) path migrated onto `linalg.WeightMat` — bit-identical, zero
  output change.** `LayerWeightsQ8` now stores each of the five big projections
  (Wqkv/OutProj/fc11/fc12/fc2) as a weight-only-Q8 `linalg.WeightMat` instead of an
  open-coded `[]int8` + `[]float32` scales pair. `LoadWeightsQ8` quantizes via
  `linalg.QuantizeInt8`, which is bit-identical to the encoder's `quantizeRowsInt8`
  (same per-row symmetric max/127 round+clamp), and the forward still drives the
  encoder's own baked-scale `matmulBTQ8Into` over the codes/scales pulled via
  `WeightMat.Int8()` — the kernel is unchanged (it is numerically distinct from
  `linalg.MatmulBTQ8`: large-M dequant-once-into-scratch). `TestModelQ8_cosineMatchesF32`
  holds at cosine 0.997, full Q8 golden/parity suite green, `-race` clean. The
  removed `LayerWeightsQ8` int8/scales fields are Experimental-tier surface. First
  of the three consumer migrations; goinfer's `vision.qmat` and `decoder.weightMat`
  migrate against the released minor.

## [1.6.0] — 2026-06-12

### Changed

- **B-panel packing for the blocked GEMM at large K — prefill 46%→69% of peak, and the
  encoder's own K=3072 fc2 +15%, bit-identically** (arm64). The cache-blocked `MatmulBT`
  above still left large-K shapes short of the K=768 tiles' ~70% (M=512×4096×4096 sat at
  46%): at large K the 8 b-rows a `Dot2x8` reads simultaneously are K·4 bytes apart and
  collide in the same L1 cache sets (associativity conflicts). The fix packs each 8-row
  b-group into a contiguous low-stride buffer (rows ~kBlock apart) before the kernel, so
  the loads are conflict-free. It copies the same values in the same order, so it stays
  **bit-identical** to the unpacked path — the encoder's fc2 (K=3072) now packs and runs
  **+15%** with golden parity unchanged. Gated to K≥2048 (the K=768 transformer dims are
  already low-stride and keep the unpacked path) and to arm64 (the packed kernel is the
  NEON `Dot2x8`; amd64 keeps its AVX2 path — AVX2 packing is deferred to §2.4). Measured:
  prefill M=512×4096×4096 **46%→69%**, fc2 M=512×3072×768 **64%→75%**. Large M (≥~2048)
  recovers less (≈53%) — the a-panel re-read needs full 3-level (Goto) blocking, a
  deferred lever. `MatmulBTInto`/`MatmulBT` dispatch into it automatically.

- **`linalg.MatmulBT` is now cache + register blocked — ~6× faster at prefill shapes,
  and the blocked GEMM is now shared, not duplicated.** `MatmulBT` was a naive
  dot-per-output span that re-streamed `b` from DRAM once per `a`-row; a cross-repo gate
  (goinfer) measured it at **~7% of this M1 Pro's f32 peak** at decoder prefill shapes —
  every kit consumer of `MatmulBT`, not just one, was paying for the missing cache
  blocking. The encoder already had a proper blocked + register-tiled GEMM (32×32×768
  tiles + Dot8x4/Dot2x8); that implementation is **hoisted into `linalg`
  (`matmul_blocked.go`) as the single home** behind `MatmulBT`, the encoder's transformer
  matmuls, and other consumers. Measured: M=512×4096×4096 prefill **7%→46% of peak
  (~6.3×)**; the K=768 transformer tiles **68–75%**. Small matmuls (e.g. attention QKᵀ)
  keep the naive span via an M·K·N threshold, so they don't regress. `MatmulBT`'s results
  now differ from the old naive order by ~1e-5 (f32 reassociation, same class as the
  v1.2.0 ann change); its documented width-invariance is **preserved** — column shards are
  aligned to the kernel's 8-column group so fan-out width stays numerically inert
  (`TestParallelWidth_bitIdentical`). `MatmulBTAcc64` (f64-exact) is unchanged for callers
  needing determinism. The encoder's golden parity is bit-identical across the move.

### Added

- **`linalg.MatmulBTInto(dst, a, b, M, K, N)` — serial cache+register-blocked GEMM into a
  caller-provided dst** (Experimental surface). The entry for consumers that own their own
  parallelism (the encoder row-splits a batch across cores; goinfer's batch/vision paths
  likewise) and want each matmul serial; for process-level column parallelism use
  `MatmulBT`. Overwrites `dst` (len ≥ M*N).

- **`linalg.Dot2x8` + 2×8 register micro-kernel for the encoder GEMM** (arm64;
  ~1.5–1.6× on the encoder's f32 matmuls). The blocked GEMM's inner kernel was
  `Dot8x4`, a 1×8 micro-kernel: one shared `a`-strip reused across 8 b-rows, but
  each b-load feeding exactly one FMLA and only 8 live accumulators — both
  load-bound and below the ~16 accumulators that hide NEON FMA latency. A
  peak-fraction gate (`BenchmarkGEMMPeakFraction`) measured it at **40–49% of this
  M1 Pro's f32 ceiling**, where the ceiling itself was *measured* — a
  register-saturating FMA micro-bench clocked **95.4 GFLOPS** (≈15 f32-FMA/cycle,
  confirming the 4-pipe Firestorm figure, not the 8 a back-of-envelope assumed).
  ≤50% ⇒ headroom. `Dot2x8` folds 2 a-rows × 8 b-rows into one call with 16
  accumulators held across the K loop, so each b-load now feeds 2 FMLAs. It
  computes each dot in the **same accumulation order** as `Dot8x4`, so results are
  bit-identical and the encoder golden parity is unchanged (no tolerance change
  needed). Wired into `encoder`'s blocked matmul for M≥2 row-pairs (the odd final
  row and amd64 keep the `Dot8x4` path). Measured: peak fraction **40%→68–73%**;
  encoder FC matmuls **1.52–1.58×** (L80 fc11 8.7→5.5 ms, L512 fc11 54.8→34.6 ms);
  end-to-end **EncodeBatch 1.36×**, single-doc encode **1.27×**. M=1 decode/gemv
  paths are untouched. arm64 NEON only; the AVX2 port is gated on Zen 4+ access
  (roadmap §2.4). cgo-free, `-race` clean, Windows cross-build verified.

- **`embed.SafetensorsFile.TensorF32` / `TensorI32` — shape-checked typed tensor
  reads** (Hard-tier surface; additive). `TensorF32(name, want...)` reads a tensor as
  `[]float32`, widening BF16/F16 to f32 and optionally asserting the shape; `TensorI32`
  is the int32 sibling (GPTQ packed tensors). Lifts the read pattern that the loaders
  hand-wrote repeatedly — the in-repo `encoder.loadF32` now delegates to it (validated
  against the CodeRankEmbed / MiniLM / SPLADE / cross-encoder loaders), and the
  cross-repo consumer (goinfer, which open-codes the same shape-checked dispatch ≥6×
  in its decoder/vision loaders) can drop its helpers at its next aikit bump. Surfaced
  by the 2026-06-12 goinfer cross-repo review.

## [1.5.0] — 2026-06-11

### Added

- **`encoder.LoadCrossEncoder` / `CrossEncoder.Score` — BERT cross-encoder reranker**
  (Experimental surface). Scores a (query, document) pair *jointly* — the trunk runs
  over `[CLS] query [SEP] document [SEP]` (token types 0/1), then the `[CLS]` hidden
  state goes through the BERT pooler (dense + tanh) and a linear classification head
  to a relevance logit; rank candidates by descending `Score`. A small additive step
  on the v1.4.0 BERT trunk: `LoadCrossEncoder` reuses `LoadBERT` and adds the pooler +
  head, and `hiddenStates` gained token-type segments for the pair. Parity-pinned to
  **cross-encoder/ms-marco-MiniLM-L-6-v2** (hugot's CrossEncoders headline + Antfly's
  reranker default) at Δ 5e-6 — both the forward and the end-to-end pipeline (aikit's
  own pair tokenization matches HF); golden via `scripts/pin_crossencoder.py`. aikit
  now covers both halves of reranking (bi-encoder + cross-encoder), cgo-free.

### Documentation

- **Blob format-stability policy decided + documented** (no code change). Serialized
  index blobs (`ann.HNSW`/`ann.FlatI8` `MarshalBinary`) are **rebuild-per-minor**
  pre-1.0 — not a stable cross-version interchange format; `Load*` rejects any other
  version with `ann.ErrFormat` (loud, never a silent misread), so the policy is
  enforced by construction. README gains a "Serialized blob formats" section; a
  FORMAT-BUMP CHECKLIST at each version const specs the next bump to bundle a reserved
  header-flags word (anti-churn) + the HNSW float32-vector alignment for a future
  zero-copy `LoadHNSWMmap`.

### Fixed

- **int8 reranker (`encoder.LoadQ8`) is now latency-competitive with f32** — was ~5×
  slower on arm64 (consumer report from ken evaluating an int8 default). Two causes,
  both fixed: (1) the q8 forward allocated per-call/per-layer scratch where the f32
  path pools it — ~4.4 GiB for a 50-doc rerank — now mirrored to the shared scratch
  arena (10 MB/op, in line with f32); (2) the bigger one, the weight-only matmul
  widened int8→f32 in a *scalar* inner loop (~26× slower than the f32 SIMD matmul),
  now dequantizes the weights once per matmul and runs the vectorized `matmulBTInto`.
  Net: q8 reaches ~f32 latency at ¼ the weight storage, with weight-only numerics
  unchanged (cosine 0.997 vs f32). Full W8A8/SDOT (even faster) was rejected — it
  quantizes activations and fell below the 0.97 reranker bar. A `-benchmem` rerank
  bench guards against silent regression.

## [1.4.0] — 2026-06-11

### Added

- **`linalg.Workspace.SetThreshold` + `(*Workspace).MatmulBT` / `MatmulBTAcc64` —
  per-Workspace parallelism scoping** (Experimental surface). The process-wide
  `SetParallelThreshold` / `SetParallelWidth` globals are now *defaults*: a Workspace
  can override the parallelization threshold (`SetThreshold`) alongside the existing
  width scoping (`SetWorkers`), so independent decode streams tune their own
  parallelism without mutating — or racing on — a global. The W8A8 path
  (`MatmulBTW8A8Into` / `Batch`) honors the scoped threshold, and the f32 matmuls
  gained Workspace methods. A zero-value Workspace inherits the global defaults;
  parallelization stays numerically inert (bit-identical results). Settles the API
  shape before `linalg` graduates from Experimental.
- **`ann.ErrFormat` + `embed.ErrFormat` — typed sentinel errors for the blob
  loaders** (additive; `embed.OpenSafetensors*` is Hard-tier, gains only a wrapped
  sentinel). Every versioned-blob load path now wraps a sentinel so callers can
  `errors.Is(err, ann.ErrFormat)` instead of string-matching: `ann.ErrFormat` across
  `Load` (HNSW), `LoadFlatI8`, and `LoadFlatI8Mmap` (bad magic, unsupported version,
  truncated / inconsistent blob — the mmap path via the shared parse, so its open/
  mmap I/O errors stay un-tagged); `embed.ErrFormat` across `OpenSafetensors*` /
  `OpenGGUF*` (bad magic, unsupported version, truncated header). Per-tensor lookups
  (tensor-not-found, use-after-Close) are deliberately not wrapped. Error messages
  are otherwise unchanged.
- **`encoder.LoadSPLADE` / `SPLADE.Expand` — in-process SPLADE expansion**
  (Experimental surface). A SPLADE model is a BERT encoder (`LoadBERT`) plus a
  masked-LM head; `Expand(text)` projects each token's hidden state to vocab logits,
  applies log(1+ReLU), and max-pools to a `sparse.SparseVec` — so learned-sparse
  retrieval runs end-to-end in-process (`Expand` → `sparse.New` / `Index.Query`), no
  Python at query time. This completes the `sparse` package: the index half shipped
  in 1.2.0, the expansion head ships now. Parity-pinned to
  naver/splade-cocondenser-ensembledistil (golden via `scripts/pin_splade.py`):
  identical term sets and cosine 1.000000 across cases. Reuses the §2.2 BERT forward
  (prefix-aware now, so `LoadBERT` also reads raw `BertForMaskedLM`). Adds a small
  `encoder → sparse` edge.
- **`embed.Load` now reads the standard Model2Vec format** (Hard-tier `embed.Load`
  gains capability — additive). Previously it required the vocabulary-quantized
  layout (`embeddings` + `mapping` + `weights` tensors, e.g. `potion-code-16M`); it
  now also loads the standard layout with only an `embeddings` tensor (token ids
  index rows directly, plain mean pooling), so **`minishlab/potion-retrieval-32M`**
  — the strongest static *retrieval* model — works (parity cosine 1.000000 vs
  `StaticModel.encode`, golden via the new `scripts/pin_retrieval.py`). Docs now
  point general-retrieval users to it over the code-tuned model. `potion-code-16M`
  is unregressed.

- **`encoder.LoadBERT` / `BERT.Encode` — MiniLM-class BERT encoder** (Experimental
  surface). A second encoder architecture alongside CodeRankEmbed, implementing the
  three axes a sentence-transformers BERT model differs on: learned ABSOLUTE
  position embeddings (not RoPE), a GELU FFN (not SwiGLU), and mean pooling (not
  CLS). `LoadBERT(dir)` + `Encode(text)` is the cgo-free equivalent of
  sentence-transformers' `.encode()`. Parity-pinned to all-MiniLM-L6-v2 (golden via
  the new `scripts/pin_minilm.py` + the §2.1 toolchain): hidden states match to
  ~1e-6 and the sentence embedding to cosine 1.000000, with aikit's WordPiece
  producing the same token ids as HF. Kept in a separate `bert.go` — the
  CodeRankEmbed path is untouched (additive, no regression). Turns "two specific
  models" into "the BERT family you already use."

### Changed

- **`linalg`: removed the unused persistent worker pool; `Workspace.SetWorkers` is
  now a per-Workspace fan-out width cap** (Experimental surface — `(*Workspace).Close`
  is removed). The spin-then-park pool (built for decode hot-worker reuse) measured
  neutral and shipped unused: the serial-decode threshold keeps M=1 decode serial —
  the regime it targeted — so it only ran where goroutine spawn is already amortized.
  Deleted 154 lines of single-dispatcher concurrency. `SetWorkers` keeps its useful
  role — capping the spawn fan-out (e.g. to the P-core count on heterogeneous CPUs) —
  now as a numerically-inert width field on the per-call spawn path; `Close` is gone
  (nothing to stop). The design + measurement live in git (commit 2df6b52).

## [1.3.0] — 2026-06-10

### Added

- **`linalg.MatmulBTAcc64` — f64-accumulating A·Bᵀ matmul** (Experimental surface).
  Same shape contract as `MatmulBT` (dst[M,N] = a[M,K]·b[N,K]ᵀ, all `[]float32`),
  but each output dot accumulates in float64 in sequential order — **bit-identical
  to a scalar f64 reference** (measured max Δ 0), not just close. For where f32
  reassociation error is amplified downstream: a transformer attention feeding a
  discrete MoE top-k router, where a ~1e-6 f32 difference flips an expert at a
  near-tie and changes generated tokens; f64 drops it to ~1e-15. Keeps the
  parallelism over N, so it's ~6.5× faster than a single-threaded scalar f64 matmul
  (and ~3.7× slower than f32 `MatmulBT`, M=512/K=128/N=2048). `MatmulBT` is
  unchanged — prefer it for dense models where f32 is fine.
- **`ann.Config.Int8` — int8-quantized HNSW** (Experimental surface). The HNSW
  graph's vectors are stored as int8 (per-vector symmetric quantization) instead of
  float32 — ¼ the vector memory, and the persisted/`//go:embed`-ed blob shrinks to
  match. Build, search, and persistence all run in the integer domain (a new
  exported `linalg.DotI8` is the node-node primitive; the query is quantized once
  per search via a prepared `queryVec` threaded through the search — the float32
  path is behaviorally unchanged). Recall is essentially unaffected:
  `TestHNSW_int8RecallGate` and `TestHNSW_int8_real` measure recall@10 Δ0.0000 vs
  the f32 HNSW on real Model2Vec embeddings (the gate the roadmap required before
  building this). The persisted format is bumped to **v3** (an int8-mode byte +
  int8 codes/scales); `Load` rejects the brief-lived v2, like the v1→v2 bump.
- **`ann.FlatI8` persistence — `MarshalBinary` + `LoadFlatI8`** (Experimental
  surface). The int8 index — the one you'd most want to `//go:embed` (¼ the float32
  memory at ~equal recall, per the benchmarks) — now serializes to a versioned blob
  and loads back query-ready, like `ann.HNSW`. Same discipline: little-endian
  versioned format, a bounds-checked cursor, an overflow-safe payload-size check
  before allocation, and a `FuzzLoadFlatI8` target (plus the previously-unwired
  `FuzzLoadHNSW`) now in the CI fuzz smoke + nightly. Quantize the corpus once
  offline, embed the bytes, skip re-quantization per process.
- **`ann.LoadFlatI8Mmap` — zero-copy mmap load + `FlatI8.Close`** (Experimental
  surface). Memory-maps a FlatI8 blob and *aliases* the int8 codes straight from
  the read-only mapping (the codes are 1-byte, so no alignment constraint), copying
  only the tiny scales — so a large embedded index is query-ready instantly (no
  parse-and-copy) and its bytes live in the OS page cache, not the Go heap.
  `Close` releases the mapping (a finalizer is the backstop); querying after Close
  panics. Non-unix falls back to a heap read (same result). HNSW zero-copy is a
  follow-up — its float32 vectors need format-level alignment and its graph is
  parsed regardless.

## [1.2.1] — 2026-06-10

Docs/CI only — no code or API changes. These edits missed the v1.2.0 tag, so
pkg.go.dev rendered a stale package graph on the module front page; this tag
corrects what it renders.

### Documentation

- **Package DAG + dependency table synced with v1.2 reality** (`README.md`,
  `docs/architecture.md`): `ann → linalg, topk`; `bm25` and `sparse → topk`;
  `bench → ann` (its only production dep — `embed` is test-only); added the
  `sparse` and `bench` nodes and the `ann → linalg` edge (`ann` scores through
  `linalg`'s SIMD dot kernels since v1.2).
- **`chunk/treesitter` lockstep wording softened** — from unconditional "versioned
  in lockstep with the core" to "tagged in lockstep whenever the submodule itself
  changes," matching practice (its code is unchanged since v1.0.0, and the
  Hard-tier `chunk.Chunker` contract means an unchanged submodule keeps working
  across core minors; no 1.1.x or 1.2.x submodule tag).
- **CI: pinned the Windows job to `windows-2025`** (was `windows-latest`) ahead of
  GitHub's 2026-06-15 runner redirect, so the image can't shift unannounced.

## [1.2.0] — 2026-06-09

### Changed

- **`embed`: `SafetensorsFile.Tensor()` now errors after `Close()`** (§3.3) instead
  of returning a tensor aliasing a possibly-unmapped region — a guard for the
  common use-after-close mistake. The `Tensor` doc gains a WRONG/RIGHT example for
  the harder held-slice-outlives-Close trap (copy out, or keep the file alive).
- **`encoder` forward is now internally pooling-parameterized** (groundwork for
  BERT-family support, §2.5; no behavior or API change). The CLS extraction in
  both f32 forwards is now a `poolOne` seam (CLS default / mean alternative, the
  batched path masking padding via `realLen`), kept unexported until a
  parity-pinned mean-pooled model exists. CodeRankEmbed stays CLS — golden
  unchanged.
- **`ann.HNSW` build is ~20% faster with 7× fewer allocations** (no graph/recall
  change). Profiling the build (which the Alg-4 default below made heavier) found
  two pure-overhead hotspots: a fresh `map` allocated per search step, and
  `container/heap`'s `interface{}` API boxing every candidate — ~23M allocations /
  3.6 GB for a 10k×256-d build. Replaced with a generation-stamped visited buffer
  (reused across searches; pooled per concurrent `Query`) and a concrete typed
  heap (no boxing). The build now does 3.3M allocs / 1.3 GB and runs ~17.2 → 13.5s
  (10k); recall is byte-for-byte identical. The remaining build cost is the Alg-4
  diversity dot products — inherent to the recall win, not overhead.
- **`ann.HNSW` now defaults to the Algorithm-4 diversity heuristic for neighbor
  selection** (Experimental tier; was plain M-nearest, Algorithm 3). The `bench`
  harness exposed that the old selection capped HNSW recall@10 at ~0.68 on
  clustered real embeddings (and barely improved with `EfSearch`) — its edges
  piled into near-clone clusters and never reached the rest of the graph. The
  heuristic fans edges across directions; on the same real Model2Vec corpus
  recall@10 went **0.68 → 1.00** (and 0.57 → 1.00 on a synthetic clustered set),
  at ~2× build cost and unchanged query latency. `Config.SimpleNeighbors` opts
  back to the cheaper-to-build Algorithm 3. The persisted-index format is bumped
  to **v2** (one byte for the selection mode); `Load` rejects the brief-lived v1.
- **`ann` similarity now uses the SIMD dot kernel.** Both backends scored every
  candidate with a scalar `float64` dot loop and didn't import `linalg` at all.
  `Flat.Query` (the brute-force scan — 100% of its query cost) and `HNSW.sim`
  (the graph-walk inner loop) now use the SIMD kernels. `Flat.Query` further
  streams 8 candidates per pass through `linalg.Dot8x4` (the shared query loaded
  once, reused across 8 vectors — the blocked-matmul a-reuse trick). Measured:
  **~7× faster Flat scan** (N=50k, d=128: 5.18 ms → 0.72 ms; the per-vector
  `linalg.Dot` swap is ~4.4× and the 8-vector streaming adds ~1.6× on top, now
  near memory bandwidth) and **~1.4× faster HNSW search** (d=64; build benefits
  via the same `sim`). **Precision:** the SIMD kernels accumulate in
  `float32` (vs the old `float64` scalar sum). For unit-norm `float32` inputs the
  per-element error is bounded — recall is unchanged (verified: 0 boundary flips,
  new-vs-`float64` top-k identical); only sub-ULP near-ties may order differently.
  HNSW is approximate by contract (accepted silently); `Flat` now documents the
  `float32`-precision scoring in its invariants.
- **`encoder` attention: vectorized the scores·V context step.** An end-to-end
  CPU profile of `Model.Encode` on real weights showed the per-head `ctx =
  scores · V` accumulation — a scalar triple-loop — was the single hottest line,
  ~⅓ of `Encode`, while the QKᵀ matmul (already SIMD) was ~2.6%. The context step
  now routes through the SIMD `matmulBTInto` (folding a per-head V transpose into
  the extract), in both `selfAttention` and `selfAttentionBatched`. Output is
  bit-exact (golden cosine 1.0, batch==single, `-race` clean). The gain is the L²
  term, so it scales with sequence length: **~2.85× single `Encode`** at ~500
  tokens, neutral (no regression) at short rerank passages.

### Added

- **`QueryFilter` on `ann.Flat`/`HNSW`/`FlatI8` — query-time logical delete**
  (Experimental surface). `QueryFilter(q, k, keep func(id int) bool)` returns only
  documents for which `keep` is true, so a live-set / tombstone applies WITHOUT
  mutating the index — keeping the immutability cornerstone (lock-free reads,
  snapshot consistency; now design rule 4 in `docs/architecture.md`). Flat and
  FlatI8 are exact; HNSW still routes the search through filtered nodes so graph
  connectivity (and live recall) holds — measured recall@10 = 1.00 under 20%
  deletion. Under heavy deletion, rebuild to purge tombstones. With the
  base+delta+fuse recipe (`Example_baseDeltaFusion`), these cover the
  changing-corpus cases without in-place mutation.
- **`embed.Truncate` — Matryoshka embedding truncation** (Experimental surface).
  Returns the first `dim` components of an embedding, L2-renormalized — a
  lower-dimensional embedding for MRL-trained models, composing with `ann.FlatI8`
  for a compounded memory cut (256→128 dims at int8 is 8× smaller than 256-d
  float32). Measured on the bundled Model2Vec slice (`TestMatryoshkaRecall`):
  recall@10 holds at **0.86 down to half the dimension (256→128)** and degrades
  only below, so half-dim truncation is free here. Input is not mutated; for
  non-MRL models truncation degrades the embedding (don't use it blindly).
- **`fuse.RSF` — Relative Score Fusion** (Experimental surface). A score-based
  alternative to the rank-based `RRF`: each ranking's raw scores are min-max
  normalized to [0,1] independently, then summed (`RSFWeighted` for a per-ranking
  tilt). Unlike RRF it preserves how *much* better one hit is than the next within
  a list — better when the per-list scores are calibrated (cosine sims, BM25 in
  one corpus); RRF stays the choice for incomparable/noisy scales. Adds `Scored`
  and the `Scores` projection helper (the score-aware counterpart of `Keys`).
- **`bm25.TokenizePlain` — general-text analyzer** (Experimental surface). A
  Unicode word tokenizer (lowercase, split on any non-letter/non-digit, no
  identifier splitting) alongside the code-tuned `Tokenize` — which over-fragments
  prose (`getUserName` → get/user/name/getusername) and breaks hyphenated/
  apostrophed words. `Build`/`Query` take pre-tokenized docs, so callers pick the
  analyzer per corpus; `Tokenize` stays the code-RAG default. Widens the audience
  to natural-language corpora.
- **`bench` package — reproducible recall + latency harness** (Experimental
  tooling). `bench.Run(corpus, queries, k, cfg)` measures, for Flat / HNSW /
  FlatI8: recall@k vs the exact Flat top-k, per-query latency percentiles
  (p50/p95/p99), build time, and index memory, rendered as a Markdown `Table`. It
  turns "parity-tested" into concrete numbers and doubles as a recall regression
  gate. Its first run surfaced — and then verified the fix for — a real recall
  problem: HNSW recall@10 on clustered real embeddings was ~0.68, which the old
  random/d=64 unit test (0.99) had masked. That drove the HNSW Algorithm-4 change
  above (recall → 1.00). FlatI8 measured 0.98–1.00 recall at ¼ the memory.
- **`ann.FlatI8` — int8-quantized dense index** (Experimental tier). The int8
  sibling of `Flat`: stores each L2-normalized vector as int8 codes + a per-vector
  scale (¼ the memory) and scores a query by int8×int8 dot through `linalg`'s W8A8
  kernel (dynamic query quantization, SIMD + parallel — W8A8 at M=1). Same
  `Hit`/`Query(q, k)` shape as `Flat`, so it's a swap-in and feeds `fuse.RRF`
  identically — the lever for embedded / RAM-constrained / `//go:embed`-the-index
  retrieval. Measured recall@10 vs exact float32 `Flat`: **1.00 on real Model2Vec
  embeddings, 0.986 on adversarial random unit vectors**, at **3.94× smaller**
  storage. Follow-ups: `FlatI8` persistence, int8 HNSW, and a binary/Hamming
  pre-filter.
- **`ann.HNSW` persistence — `MarshalBinary` + `Load`** (Experimental tier). The
  graph was rebuilt per process; now a built index serializes to a versioned byte
  blob (`MarshalBinary`, also `encoding.BinaryMarshaler`) and reloads query-ready
  via `Load([]byte)` — the `//go:embed`-an-index pattern: build the graph once
  offline, embed the bytes, load at startup. The format is versioned from day one
  (magic + version, rejects unknown versions) and `Load` validates graph integrity
  — out-of-range neighbor ids, layer-inconsistent edges, truncation — so a corrupt
  or hostile blob returns an error rather than panicking or OOM-ing (fuzzed). A
  round-trip reproduces identical `Query` results; `MarshalBinary` is deterministic.
- **`sparse` package — learned-sparse (SPLADE-style) retrieval** (Experimental
  tier). The third retrieval signal alongside dense (`ann`) and lexical (`bm25`):
  an inverted index over sparse document vectors scored by sparse dot product
  (`score(q,d) = Σ_t q_t·d_t`). `Hit.Index` matches `ann.Hit`, so a sparse ranking
  feeds the existing `fuse.RRF` flow identically. This is the inference-OPTIONAL
  half — `New`/`Query` operate on pre-computed `SparseVec` values (term id →
  weight) produced by any SPLADE-family model out of band; an in-process masked-LM
  expansion head (reusing `encoder`'s NomicBert machinery) is a planned follow-up.
  Pure Go, immutable-after-`New` (concurrent-`Query`-safe), validated against a
  brute-force sparse-dot reference.
- **amd64 AVX2 fused `MatmulBTW4A8` kernel** (`dot_w4a8_amd64.s`,
  `quant_w4a8_amd64.go`) — completes the v1.1.0 follow-up: the int4×int8 decode
  kernel now has an amd64 path, not just arm64. Same shape as the arm64 kernel —
  a nibble-unpack prologue feeding the proven `dotI8AVX2` sign-extend body
  (VPMOVSXBW+VPMADDWD+VPADDD), gated by `hasAVX2`; non-AVX2 amd64 keeps the scalar
  reference. Validated on Zen 2 (Ryzen 7 3700X): bit-exact vs the scalar oracle,
  race-clean, ~1.7–1.9× of W8A8 and ~32× faster than `MatmulBTQ4` at M=1 decode.
  A VNNI (`VPDPBUSD`) variant behind the same CPUID gate remains a follow-up.

### Security / Fixed

- **Hardened the GGUF and safetensors parsers against hostile inputs.** Both
  parse untrusted files, and several untrusted size fields drove allocations or
  slice bounds directly. Fixed (found by new fuzzers, `embed/*_fuzz_test.go`):
  - GGUF `tensorCount`/`kvCount`/`nGroups` and array/string lengths could be
    enormous or overflow `int` when narrowed, causing OOM (`make(map, ~5e10)`)
    or a slice-bounds panic. Untrusted counts are now bounded by the remaining
    input and `make()` hints are clamped; over-large lengths return an error.
  - safetensors header-length check `len(data) < 8+headerLen` overflowed for a
    `headerLen` near 2⁶⁴, passing the guard and panicking on the slice. Compared
    without the add now.

  All three parse entrypoints (`OpenGGUFBytes`/`parseGGUF`, `parseSafetensors`,
  `parseShardIndex`) now return an error rather than panic/OOM on any input. The
  OOM repro is committed as a regression seed; CI runs a short fuzz smoke.
- **Hardened the GGUF dequant path** (`Tensor`/`RowDequantizer`, `FuzzGGUFDequant`).
  The tensor directory's dims and data offset are untrusted; fuzzing found two
  more crashes:
  - `∏dims` (element count) overflowed `int` for hostile dims, wrapping the
    byte-size check and OOM-ing `make([]float32, n)`. The count is now computed
    with a check-before-multiply and bounded by the data section (no supported
    type packs fewer than ~0.5 bytes/element).
  - the tensor data-range check `offset + nbytes > len(data)` overflowed `uint64`
    for an `offset` near 2⁶⁴, passing the guard and panicking on the slice — same
    fix as safetensors (compare without adding).
  Both repros are committed as regression seeds; the dequant fuzzer is in the CI
  smoke set.

### Documentation

- `linalg` now has a package `doc.go` with the kernel-dispatch map (which kernel
  fires on which CPU, and why), and `Dot8x4` documents its large-K throughput
  cliff with the "tile K to ≤~768" guidance. README's model-fetch quick start no
  longer requires `ken` — it uses the Hugging Face CLI directly.

## [1.1.1] — 2026-06-08

### Added

- **amd64 AVX2 fused kernel for `linalg.MatmulBTW4A8`** — the follow-up promised in
  1.1.0. The int4×int8 *decode* (M=1) path now has a SIMD kernel on amd64, not just
  arm64: a nibble-unpack prologue (16 packed bytes → 32 centered int8 weights) feeds
  the proven `dotI8AVX2` body (`VPMOVSXBW` + `VPMADDWD` + `VPADDD`), gated by
  `hasAVX2` (non-AVX2 amd64 keeps the scalar reference). Validated on Zen 2 (Ryzen 7
  3700X): bit-for-bit vs the scalar oracle, race-clean; at M=1 decode ~1.7–1.9× of
  `MatmulBTW8A8` and ~32× faster than `MatmulBTQ4`, on par with the arm64 SDOT
  kernel. A VNNI (`VPDPBUSD`) variant for Zen 4+ / Cascade Lake+ remains a follow-up
  behind the same CPUID gate. No signatures changed.

## [1.1.0] — 2026-06-08

### Added

- **`linalg.MatmulBTW4A8` — int4-weight × int8-activation matmul**, the integer
  analogue of `MatmulBTW8A8` and the fast int4 *decode* (M=1) path that
  `MatmulBTQ4` structurally can't be. `MatmulBTQ4` (f32 activations) is
  dequant-bound at M=1 — profiling put ~72% of decode in the per-weight f32
  dequant, which the v1.0.1 column-outer reuse only amortizes at M>1. W4A8 stays
  in the integer domain: a fused arm64 NEON+SDOT kernel streams each weight row,
  unpacking int4 nibbles to int8 in-register (the only new asm — it reuses the
  proven `dot_i8dp` SDOT body) and emitting per-group int32 dots that Go folds
  with the f32 group scales. No per-weight f32 dequant, no per-group Go↔asm
  transition.

  Result on Apple M-series (group 32): W4A8 at M=1 is **~2.0–2.3× of
  `MatmulBTW8A8`** and **~23× faster than `MatmulBTQ4`** (e.g. the 1.5B MLP shape
  K=1536,N=8960: 19.2 ms → 0.80 ms) — int4 CPU decode goes from ~28× slower than
  int8 to ~2×, i.e. usable. Output matches the dequant-f32 reference within the
  W8A8 tolerance (relL2 ≈ 0.008 ≤ 5e-2); the fused kernel is bit-exact vs the
  scalar reference on the integer accumulation.

  arm64 (DotProd) ships the fused kernel; **amd64 and non-DotProd arm64 use the
  pure-Go scalar reference** for now (correct, not yet SIMD-fast) — the amd64
  AVX2/VNNI fused kernel is a follow-up to be validated on the Linux box.
  `MatmulBTQ4` is unchanged and remains the f32-activation / prefill path. No
  existing signatures changed.

## [1.0.1] — 2026-06-06

### Fixed

- **`linalg.MatmulBTQ4` int4 matmul performance** — was ~28× slower than the
  int8 path in goinfer's 1.5B decode; the "SIMD" kernel was even slower than its
  own scalar fallback. It did `K/group` tiny 32-wide `dotF32` calls per output,
  so per-call SIMD setup + horizontal-reduction overhead swamped the work. Now it
  dequantizes each weight row ONCE into a full K-wide f32 scratch (via
  `DequantizeRowInt4`) and runs a single vectorized `dotF32` over the whole row —
  mirroring `MatmulBTQ8` — and reuses that dequant across the M activation rows
  (column-outer). Q4 is now within ~1.8× of Q8 at M=1 and *faster* than Q8 at
  M=64 (it streams each weight once; Q8 re-widens per row). Output is
  bit-identical to the `DequantizeRowInt4`-then-`MatmulBT` reference (the parity
  test's oracle) — perf only, numerics unchanged. No API/signature change.

## [1.0.0] — 2026-06-06

First stable release. No functional change since 0.5.2 — 1.0 is the commitment
that the **Hard tier** (the retrieval core: `topk`, `ann.New`/`Flat.Query`/`Hit`,
`bm25`, `fuse`, `embed` core + `OpenSafetensors*`, `encoder.Load`/`Model`/
`Encode`/`Encoder`, `chunk`) now follows semver — no breaking changes before a
v2.0. The Hard tier was verified backward-compatible across the 0.4.x and 0.5.x
minors (`apidiff`, zero incompatible changes).

The **Experimental** tier (`linalg`, `encoder.Backend`, `ann.HNSW`,
`encoder.LoadQ8`/`ModelQ8`, the mmap loader variant, the concrete chunker
structs, `chunk/treesitter`) ships but is explicitly **excluded** from the 1.0
compatibility guarantee and may change in any release — see
[README.md](README.md#stability-tiers).

## [0.5.2] — 2026-06-05

### Changed

- **W8A8 matmul re-blocked column-outer** (`w8a8Span`, `w8a8BatchSpan`): each
  weight row is now loaded once and reused across the M activation rows, instead
  of re-streamed per row. At M>1 — speculative-decode verify (M=K), prefill, the
  encoder — this streams the (bandwidth-dominant) weight matrix once rather than
  M times. **M=1 single-token decode is unchanged** (one row either way), and the
  output of every element is the same `float32(dotI8(aq[i],bQ[j]))·scales`
  expression regardless of loop order, so it's **bit-identical for any M**
  (verified: M>1 output matches stacked per-row M=1 calls; `-race` green).
  Register-tiling the M loop (an int8 multi-row kernel) is a possible follow-up.

## [0.5.1] — 2026-06-05

### Added

- **`linalg.SetParallelWidth(n)` / `ParallelWidth()`** — cap the number of worker
  shards a parallel matmul fans out to (0 = GOMAXPROCS, the default). Orthogonal
  to `SetParallelThreshold` (whether to parallelize vs how many shards). Lets a
  consumer narrow the fan-out to ~the P-core count to avoid E-core stragglers at
  the fork/join barrier on heterogeneous CPUs. Numerically inert — parallel
  matmuls partition output columns, so any width is bit-identical (verified at
  widths 1–8). aikit's default stays GOMAXPROCS; the consumer that knows its
  workload + machine sets it.

## [0.5.0] — 2026-06-05

### Added

- **`linalg.MatmulBTW8A8Into(ws, …)`** — W8A8 matmul with a caller-supplied
  `*Workspace` for the quantized-activation scratch, so a steady-state decode
  loop allocates **zero** per matmul (the allocating `MatmulBTW8A8` stays, now a
  thin wrapper). It also quantizes each activation row **once** instead of once
  per parallel worker. Output is bit-identical to `MatmulBTW8A8`.
- **`linalg.MatmulBTW8A8Batch(ws, a, M, K, ops)`** + **`W8A8Op`** — run several
  W8A8 matmuls that share one activation (fused q/k/v or gate/up) in a single
  parallel region: one quantize + one goroutine fork/join instead of per-matmul.
  Weights are read in place, so a consumer that aliases int8 weights zero-copy
  gets the dispatch reduction with **no concat copy**. Bit-identical to calling
  `MatmulBTW8A8Into` per op.
- **`linalg.Workspace`** — reusable scratch buffers for the above (one per
  goroutine / decode stream; not safe for concurrent use).
- **`linalg.SetParallelThreshold` / `ParallelThreshold`** — process-wide knob
  for the MAC count at/above which matmuls parallelize, for end-to-end tuning.
- **`Workspace.SetWorkers(n)` / `Close()`** *(opt-in, experimental)* — give a
  Workspace a persistent pool of `n` worker goroutines that spin briefly before
  parking, so a decode stream's back-to-back matmuls reuse hot workers instead
  of spawning + parking per call (and the parallel path drops from ~per-dispatch
  allocs to ~zero). Single-dispatcher only (one per stream); `Close` stops the
  workers. The zero-value Workspace has no pool — the default and the encoder's
  concurrent-forward path are unchanged. The win is workload-dependent (a warm
  microbenchmark can't show it); enable it and measure end-to-end.

### Changed

- **Matmul parallel threshold raised** to 16.78M MACs (was 32768) so M=1
  single-token decode projections run **serially** — that regime spent most of
  its CPU in goroutine park/wake for no speedup. Prompt/prefill and the encoder
  (large M) still parallelize (a ~3× win there is unchanged). No numeric change;
  purely *when* the fork/join happens.

## [0.4.2] — 2026-06-04

### Added

- **`embed.OpenGGUFBytes(raw)`** — parse a GGUF model from an in-memory byte
  slice (aliased, not copied), no filesystem touch. For `//go:embed`-ed or
  downloaded-in-memory models and read-only environments with no writable temp
  dir. `Close` is a no-op for the bytes-backed file.

## [0.4.1] — 2026-06-04

### Fixed

- **Windows build.** `embed` referenced `syscall.Mmap`/`Munmap`/`PROT_READ`/
  `MAP_PRIVATE` unconditionally, so the whole module failed to compile on
  `GOOS=windows` (and any non-unix target). The mmap implementation is now
  build-tagged: real memory-mapping on unix (`embed/mmap_unix.go`), and a
  heap-read fallback elsewhere (`embed/mmap_other.go`) with identical API and
  results. `OpenSafetensorsMmap` / `OpenGGUFMmap` behave the same; on Windows the
  bytes live in the Go heap instead of the OS page cache. No new dependencies.
- CI now builds + tests on `windows-latest` alongside Linux.

## [0.4.0] — 2026-06-04

### Changed (breaking, pre-1.0)

- **Split the LLM runtime out to [`goinfer`](https://github.com/townsendmerino/goinfer).**
  `decoder`, `tokenizer`, `constrain`, and the `demo/` generation CLI moved to the
  new `goinfer` module (which depends inward on aikit). aikit is now a focused,
  cgo-free retrieval toolkit; goinfer carries the generation stack and the cgo
  WebGPU backend.
- **`internal/linalg` → public `linalg`.** The SIMD dot/matmul + int8/int4 quant
  kernels are now an importable package (shared across the repo boundary).
- **`encoder` gained a pluggable `Backend`** (`RegisterBackend`/`NewBackend`) so
  GPU acceleration is provided by the opt-in `goinfer/gpu` module under `-tags gpu`
  — `encoder` itself carries no `webgpu` (cgo) dependency.
- **`chunk/treesitter` is now its own module** (`…/aikit/chunk/treesitter`,
  versioned `chunk/treesitter/vX.Y.Z`), quarantining the `gotreesitter` dependency
  so the core graph has no cgo.
- The root module's only dependency beyond stdlib is `golang.org/x/text`; a CI
  guard fails the build if `webgpu`/`gotreesitter` ever leak into the core graph.

## [0.3.0] — 2026-06-03

### Changed

- **Parallel weight loading** — the per-layer tensor dequant + re-quant (the bulk
  of load time, and independent per layer over the read-only mmap) now fans out
  across cores (`parallelLayers`, GOMAXPROCS workers), for both the GGUF and
  safetensors paths. The Mellum2-12B Q4_K_M GGUF load dropped from **~2 min to
  ~20 s** (`--quant int4`); race-clean. Output is unchanged (deterministic
  per-tensor work).
- **Streaming GGUF dequant → resident quant (no full-f32 round-trip).** The GGUF
  loader used to dequantize each tensor into a whole `[rows·cols]` f32 buffer and
  then re-quantize it; for a 12B model the largest tensors are hundreds of MB that
  stream to DRAM and back per tensor. Now each tensor is dequantized **row-by-row
  into a one-row scratch** and quantized straight into the resident int8/int4
  arrays (`embed.GGUFFile.RowDequantizer` drives `decoder.streamQuantized`), so the
  f32 intermediate stays in cache and the full-tensor allocation is gone. The RoPE
  q/k permutation — being a pure row reorder — is folded into the dequant order
  (rows pulled in HF order) instead of permuting a separate f32 buffer. Bit-
  identical to the old path by construction (the per-row primitives are the same
  ones `QuantizeRowsInt8`/`QuantizeGroupsInt4` use): every GGUF forward-parity test
  holds its exact prior cosine — Q8_0 0.99996, Q4_K_M 0.9975, int4-resident 0.9946,
  Mellum-12B runs — across Q8_0/Q4_0/Q4_K/Q6_K × f32/int8/int4 × plain/permuted/MoE
  tensors (`TestDequantRange_streamMatchesWhole` + the GGUF parity suite).
- **Quantized matmuls are now SIMD** — `linalg.MatmulBTQ4` and `MatmulBTQ8` widen
  each weight group/row into a reused scratch buffer and run the AVX2/NEON
  `dotF32` kernel over it (applying the scale at write-back), instead of a scalar
  multiply-accumulate loop. On a decode-step shape (M=1, K=N=2048): int4 **~6.7×**
  (8.3 → 1.2 ms), int8 **~6.9×** (3.0 → 0.43 ms). Outputs unchanged within float
  reassociation (`TestMatmulBTQ4_matchesDequant` relL2 ≤ 1e-5); decoder quant
  accuracy identical. (An int8×int8→int32 fixed-point kernel could go further.)
- **`embed.OpenGGUFMmap`** — memory-map a `.gguf` (read-only, MAP_PRIVATE)
  instead of `os.ReadFile`-ing it onto the heap, so the raw quantized bytes live
  in reclaimable page cache. `decoder` and `tokenizer` GGUF loads now use it:
  the decoder dequantizes tensor-by-tensor off the mapping then `Close`s it
  (weights are fresh copies, so nothing dangles), and `tokenizer.LoadGGUF` no
  longer pages in the multi-GB weights at all to read head-of-file metadata (its
  GGUF test dropped from ~0.5 s to ~0.03 s). Parse is bit-identical to the heap
  path (`TestGGUFMmap_matchesHeap`). Combined with streaming int8 below, a big
  quantized `.gguf` no longer needs the whole file on the heap *plus* the model
  in f32 to load. Unix only (`syscall.Mmap`), like `OpenSafetensorsMmap`;
  `OpenGGUF` (heap) remains for other platforms.
- **Streaming int8 quantization at load** — `decoder.Load(…, Quant: "int8")` now
  quantizes each matmul tensor to per-row int8 the moment it is read and frees
  its f32 before the next tensor loads, instead of materializing the whole model
  in f32 and quantizing afterward. The transient footprint drops from the whole
  model in f32 to the int8 model + one tensor's f32 — so a big quantized
  checkpoint loads in roughly a quarter of the RAM. Covers the safetensors,
  GPT-2, and GGUF paths; a quantized `.gguf` lands resident as int8 (the demo
  chats from a bare `.gguf` under `--quant int8`). Forward output is unchanged
  (it quantizes the same weights, just earlier); validated by the new
  `TestGGUF_int8_resident` (argmax + 0.9998 cosine vs the f32 oracle) and the
  unchanged `TestQuantInt8_accuracy`. Public `LoadWeights`/`LoadWeightsFromFS`
  signatures are unchanged.

### Added

- **GGUF IQ2_S + IQ3_S dequant (grid-codebook quants).** The two grid-codebook IQ
  types: each block packs grid indices + packed sign bits + 4-bit sub-scales, and
  the kernel looks up an 8-wide (IQ2_S) or 4-wide (IQ3_S) int8 pattern from a large
  codebook, applies the per-element sign, and scales (`dequantIQ2SBlock` /
  `dequantIQ3SBlock`). The grids (IQ2_S 1024×8, IQ3_S 512×4) are generated
  byte-exact from llama.cpp's `gguf` reference into `embed/iq_grids.go`
  (`scripts/gen_iq_grids.py`), not hand-transcribed. Pinned **bit-exact (Δ=0) vs
  the `gguf` reference** (`TestIQDequant_matchesReference`). Remaining unimplemented:
  IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS (rarer extreme-low-bit grid quants).
- **GGUF IQ4_NL + IQ4_XS dequant (codebook quants).** The two tractable IQ types
  — both built on a shared 16-entry non-linear codebook (`kvaluesIQ4NL`) rather
  than the grid lookups of the IQ2*/IQ3* family. `dequantIQ4NLBlock` is a 32-block
  (a nibble per element indexing the codebook, scaled by the f16 block scale);
  `dequantIQ4XSBlock` is a 256-superblock of eight 32-sub-blocks, each with a
  6-bit scale assembled from `scales_l`/`scales_h` (recentered by −32) times the
  super f16 scale. Parity-gated **bit-exact (Δ=0) against llama.cpp's `gguf`
  Python reference** over deterministic blocks — codebook quants have no
  convenient small-model f32 oracle, so the kernel is pinned directly, every value
  (`TestIQDequant_matchesReference`; golden via `scripts/pin_iq_dequant.py`). The
  grid-codebook IQ2*/IQ3* types remain unimplemented.
- **GGUF Q2_K + Q3_K + Q5_K dequant.** Three more K-quant block types on the
  existing GGUF seam, so `Q2_K` / `Q3_K_M` / `Q5_K_M` files (and any mix using
  them) load: `embed` gained `dequantQ5KBlock` (the Q4_K scale/min packing plus a
  5th bit per element from `qh`), `dequantQ3KBlock` (the 6-bit-scale aux unpack +
  the `hmask` 3rd bit lifting each 2-bit code to [−4,3]), and `dequantQ2KBlock`
  (4-bit scale+min per sub-block, 2-bit quants — the coarsest, no high-bit mask).
  Validated against the committed f32 llama oracle on real TinyLlama mixes —
  Q5_K_M **cosine 0.9991**, Q3_K_M **0.9925**, Q2_K **0.9832** (argmax preserved
  throughout), slotting in order between Q4_K_M (0.9975) and Q8_0 (0.99996) as
  expected (`TestGGUF_Q5_K_M_parity` / `TestGGUF_Q3_K_M_parity` /
  `TestGGUF_Q2_K_parity`). The supported K-quants are now Q2_K/Q3_K/Q4_K/Q5_K/Q6_K
  (only the codebook IQ* types remain unimplemented).
- **Shared-expert MoE (Qwen-MoE / `qwen2_moe`).** A new architecture: qwen2's
  attention (q/k/v bias, no QK-norm) with the FFN replaced on every layer by a
  sparse router + top-k experts **plus an always-on shared expert** — a gated
  SwiGLU MLP at `shared_expert_intermediate_size`, scaled by
  `sigmoid(shared_gate·h)` and added to the routed sum (HF Qwen2MoeSparseMoeBlock).
  Adds `MoEConfig.SharedIntermediateDim`, the `SharedExpert`/`SharedGate` weights,
  and the `qwen2_moe` descriptor + tensor schema (`mlp.shared_expert.*` /
  `mlp.shared_expert_gate`). Validated structurally against HF on a tiny random
  Qwen1.5-MoE checkpoint — argmax + every sampled logit match, **cosine ~1.0**
  (`TestQwen2Moe_forwardParity`). Unlocks Qwen1.5-MoE-A2.7B / Qwen2-57B-A14B.
- **Gemma 3 GGUF architecture.** The most involved GGUF arch: `ggufConfig`
  dispatches `gemma3`/`gemma3_text`, and the loader maps the gemma3.* metadata onto
  the existing descriptor — sandwich norms (the new `post_attention_norm` /
  `post_ffw_norm` loads), QK-norm, GeGLU, the √hidden embed scale, the 5:1
  sliding/global pattern with dual RoPE bases, and the tied head. Two gemma-specific
  GGUF quirks handled: it's NEOX-rope (no q/k permute), and llama.cpp **bakes
  Gemma's (1+w) norm offset into the stored `*norm.weight`** — which the package's
  `RMSAddOne` forward would double — so every gemma norm has the 1 subtracted back
  out at load (`vnorm`, gated on `RMSAddOne`; no-op for the other archs). A bare
  gemma-3-270m Q8_0 GGUF runs end-to-end vs the f32 oracle — argmax matches, cosine
  **0.9998** (`TestGGUF_gemma3_parity`).
- **Qwen3 GGUF architecture.** `ggufConfig` dispatches `qwen3`: versus qwen2 it
  drops the q/k/v bias and adds **QK-norm** (per-head RMSNorm over an explicit
  `head_dim`, before RoPE). The loader already had the QK-norm load, tied-LM-head,
  and NEOX no-permute paths, so this is just the `qwen3.*` metadata mapping. A bare
  Qwen3-1.7B Q8_0 GGUF runs end-to-end vs the f32 oracle — argmax matches, cosine
  **0.9998** (`TestGGUF_qwen3_parity`).
- **Qwen2 GGUF architecture.** `ggufConfig` now dispatches `qwen2` (Qwen2/Qwen2.5)
  in addition to `llama` and `mellum`: the `qwen2.*` metadata maps onto the same
  descriptor, and the GGUF weight builder loads the q/k/v projection **biases**
  (the one thing qwen2 adds over llama). A subtlety the new path gets right: the
  q/k weight (and bias) permutation is gated on the rope type — llama.cpp permutes
  only NORM-rope archs (llama, mellum), while qwen2 is NEOX-rope and stays in HF
  order (`ggufQKPermuted`), so a wrong unconditional un-permute is avoided. A bare
  Qwen2.5-0.5B Q8_0 GGUF runs end-to-end: argmax matches the f32 oracle, cosine
  ~0.997 (`TestGGUF_qwen2_parity`, skip-when-absent). Unknown archs default to
  NEOX (no permute), the common modern case.
- **Exact Mellum2 byte-level tokenizer parity.** Mellum2's pre_tokenizer is
  `Sequence[Digits{individual_digits}, ByteLevel]` (no normalizer) — the `Digits`
  stage isolates each digit *before* the GPT-2 split, so a leading space never
  attaches to a digit (`" 1"` → `Ġ` + `1`, not the single `Ġ1`). The byte-level
  pipeline now reproduces this: a `splitDigits` knob (detected from a
  `Digits{individual_digits}` node in `tokenizer.json`, and from
  `tokenizer.ggml.pre == "mellum2"` on the GGUF path) pre-segments each gap so the
  GPT-2 regex sees digits in isolation. Validated byte-exact against an HF
  `tokenizers` oracle (`mellum2_tokenizer_golden.json`, 20 code-heavy prompts) on
  both the `tokenizer.json` and bare-GGUF paths (`TestByteLevel_mellum2GoldenParity`,
  `TestLoadGGUF_mellum2DigitParity`). Other byte-level families are unchanged
  (`splitDigits` defaults off).
- **GPTQ + AWQ (safetensors-resident int4).** The decoder loads HF int4
  checkpoints — where each linear ships as packed int4 (`qweight`/`qzeros`/
  `scales` ± `g_idx`) instead of an f32 `.weight` — detected from `config.json`'s
  `quantization_config` (`quant_method: gptq | awq`, 4-bit). `gptqReconstruct`
  un-packs the AutoGPTQ layout (`[in/8,out]`, `w = (code-(zero+1))·scale`, group
  via `g_idx` so **act-order** works); `awqReconstruct` un-packs the AutoAWQ GEMM
  layout (`[in,out/8]`, packed along the OUTPUT dim, with the `[0,4,1,5,2,6,3,7]`
  nibble de-interleave and a no-`+1` zero-point). Both transpose to `[out,in]`
  and stream through the same int8/int4 re-quant path, so a GPTQ/AWQ model can
  also run resident-int4. Embeddings/norms/LM head stay bf16/f16. Validated
  against the committed f32 oracle for the *same* model (TheBloke/TinyLlama-1.1B
  -Chat-v1.0-{GPTQ,AWQ}, 4-bit g128): argmax preserved, **cosine 0.991 (GPTQ) /
  0.996 (AWQ)** vs f32 (`TestGPTQ_parity` / `TestAWQ_parity`, skip-when-absent).
  Adds `embed.Tensor.Int32s`.
- **Mellum2 — runs end-to-end from a bare GGUF.** The decoder runs JetBrains
  Mellum2 (`model_type: "mellum"`, a 12B-A2.5B MoE code model): the `mellum`
  adapter combines axes we already had — a sparse MoE on every layer (64 experts,
  top-8, with the narrower `moe_intermediate_size` expert FFN), a 3:1 sliding/full
  attention interleave (`layer_types`), and **QK-norm** — plus the one new piece,
  **YaRN** RoPE. YaRN is HF-exact (`_compute_yarn_parameters`: the NTK-by-parts
  inv-freq blend + the `attention_factor` mscale), validated against a pinned
  reference (`TestYarn_matchesHF`, rel ≤ 1e-12), slotting into the dual-table RoPE
  via a new per-attention-type scaling path (`ropeScalingLocal`) and the nested
  `rope_parameters` config (YaRN on full layers, plain RoPE on sliding layers).
  Also usable for any long-context Qwen/Llama with `rope_scaling: {"rope_type":
  "yarn"}`.

  The **GGUF path** loads it with no sidecar: `ggufConfig` dispatches on
  `general.architecture`, building the Mellum descriptor (incl. YaRN + the
  sliding/full pattern) from `mellum.*` metadata; `buildWeightsFromGGUF` handles
  the **stacked** expert tensors (`ffn_{gate,up,down}_exps` sliced per expert),
  the QK-norm tensors (un-permuted to match the q/k RoPE permute), and the new
  **Q5_0** dequant the Q4_K_M mix uses. Verified end-to-end: a real
  Mellum2-12B Q4_K_M GGUF generates coherent Python under `--quant int4` in pure
  Go (`TestMellumGGUF_runs`, skip-when-absent). Also fixes the safetensors mellum
  path, which was missing the QK-norm tensors.
- **GGUF Q5_0 dequant** (`embed`) — the legacy 5-bit block type (some Q4_K_M
  mixes use it), with an exact unit test.
- **`constrain` package — constrained / structured decoding.** A logit mask that
  forces a model's output to satisfy a grammar: at each step every vocab token
  whose bytes would break the grammar is set to −∞, and EOS is masked until the
  output is a complete document. Ships a streaming **JSON** grammar (byte-level
  pushdown automaton, RFC 8259) — so a small model *physically cannot* emit
  malformed JSON. It plugs into the new `decoder.SamplingParams.LogitProcessor`
  hook (`constrain.Masker.Process` matches the signature) and is stdlib-only (the
  vocab→bytes map is injected as a func, e.g. `tokenizer.TokenText`). The guarantee
  is proven structurally: a hard-invariant test drives the masker with *random*
  logits over a synthetic vocab and confirms the output is always valid per
  `encoding/json` (`TestConstrainedDecode_alwaysValidJSON`). `demo/gemma --json`
  shows it end-to-end (a 1B model emits a valid JSON object). `StopWhenComplete`
  ends generation at the first complete document.
- **`decoder.SamplingParams.LogitProcessor`** — an optional per-step hook,
  `func(generated []int, logits []float32)`, called after the forward pass and
  before sampling so a caller can mask/bias logits (the seam for constrained
  decoding; can also gate EOS).
- **`tokenizer.Tokenizer.TokenText(id) []byte`** — the raw surface bytes a single
  token contributes (no whole-sequence post-processing), for mapping a vocabulary
  onto a byte-level grammar.
- **int8×int8 (W8A8) quantization** (`decoder.Load(…, Quant: "int8int8")`) — in
  addition to the weight-only int8, this quantizes the activations to int8 on the
  fly (dynamic per-row scale) and runs a true integer matmul: `linalg.dotI8`
  accumulates int8×int8→int32, with hand-written SIMD kernels — AVX2 on amd64
  (`dotI8AVX2`: VPMOVSXBW → VPMADDWD → VPADDD) and **NEON on arm64** (`dotI8NEON`:
  SMULL/SMULL2 → SADALP, base ARMv8, validated bit-exact under qemu-aarch64) — and
  a scalar fallback elsewhere. **~3.4×** faster than the f32-widen weight-only int8 on a
  decode-step shape (428 → 125 µs, K=N=2048). It is lossier (activations are also
  quantized): gemma cosine 0.9979 vs 0.9996, argmax preserved
  (`TestQuantInt8I8_accuracy`) — so it is opt-in; plain `int8` stays weight-only
  (f32 activations) for the higher accuracy.
- **ARMv8.2 DotProd (SDOT) int8 kernel.** On arm64 cores with the DotProd
  extension (Apple Silicon, Graviton2+, Neoverse, recent Cortex-A), `dotI8` now
  uses an `SDOT`-based kernel (`dotI8SDOT`) — one instruction folds 16 int8 pairs
  straight into a 4-lane int32 accumulator, replacing the base kernel's four
  (`SMULL`+`SMULL2`+`SADALP`+`SADALP`); four accumulators hide its latency.
  Selected at init by **runtime feature detection** with no new dependency:
  `detectDotProd` reads `HWCAP_ASIMDDP` from `/proc/self/auxv` on linux (true on
  Apple Silicon for darwin), falling back to the base `SMULL/SADALP` kernel where
  absent. Both kernels are bit-exact to the scalar reference, validated under
  qemu-aarch64 across `-cpu max` (DotProd → SDOT) and `-cpu cortex-a72` (no
  DotProd → base) — `TestDotI8SDOT_matchesScalar` / `TestDotI8_matchesScalar`.
- **Byte-level GGUF tokenizer** — `tokenizer.LoadGGUF` now also handles the
  byte-level family (`tokenizer.ggml.model == "gpt2"`: Llama-3 / Qwen / GPT-2),
  not just SPM/llama. It dispatches "gpt2" to the existing `modeByteLevel`
  pipeline and reads the pretokenizer knobs (digit-run cap, NFC, ignore_merges)
  from `tokenizer.ggml.pre` — the GGUF analogue of reading them from
  tokenizer.json. So a bare byte-level `.gguf` (the common modern instruct quant)
  now chats end-to-end. Parity-gated against a real Llama-3.2-1B-Instruct GGUF:
  `LoadGGUF` matches `Load` on the same model's tokenizer.json id-for-id
  (`TestLoadGGUF_byteLevelMatchesJSON`), and that json path is HF-golden-validated
  for the family.
- **int4 weight quantization** (`decoder.Load(…, Quant: "int4")`) — group-wise
  symmetric 4-bit on the projections (group size 32: a per-group f32 scale, two
  nibbles per byte; `linalg.QuantizeGroupsInt4` + a dequant-per-tile
  `MatmulBTQ4`), ~⅛ f32 on those weights. The token embedding **and** LM head
  stay int8 (they are the tied head — 4-bit there flips the argmax), mirroring
  how GGUF Q4_K_M keeps `token_embd`/`output` at Q6_K. Streams at load and works
  for safetensors, GPT-2, and GGUF (the demo chats from a bare `.gguf` under
  `--quant int4`). Validated on TinyLlama 1.1B: argmax preserved, cosine 0.994
  vs f32 (on par with Q4_K_M's own 0.9975). int4 is a big-model tool — on a 270M
  it is lossy enough to move the top token, so its strict gate runs on TinyLlama.
- **`tokenizer.LoadGGUF`** — build a `Tokenizer` from a bare `.gguf` file's
  embedded metadata (vocab + merges + special-token ids), no `tokenizer.json`
  needed. Covers the SentencePiece byte-fallback family
  (`tokenizer.ggml.model == "llama"`: Llama-2/Mistral/TinyLlama), reusing the
  `modeGemma` merge-rank core plus a `▁` dummy-prefix knob (prepend on encode,
  strip one leading space on decode). Parity-gated against HF `tokenizers` on
  TinyLlama (`testdata/tinyllama_tokenizer_golden.json`, pinned by
  `scripts/pin_tinyllama_tokenizer.py`). A bare `.gguf` now chats end-to-end —
  `demo/gemma` detects a `.gguf` path and tokenizes from it.
- `tokenizer.Load` now honors a SentencePiece `Prepend "▁"` normalizer (and the
  paired leading-space strip on decode), so non-Gemma SPM `tokenizer.json`
  files tokenize correctly; Gemma (no Prepend) is unchanged.

## [0.2.0] — 2026-06-03

Generative half of the toolkit lands. Two new public packages — `decoder` and
`tokenizer` — turn aikit from "embed + retrieve" into "embed + retrieve +
generate", in pure Go with no cgo, validated to HuggingFace parity across a
broad slice of the open-weights ecosystem.

### Added

- **`decoder` package** — autoregressive decoder-only LLM inference as a single
  generic forward pass parameterized by an `Architecture` descriptor resolved
  from the checkpoint. Validated to logit/argmax parity against HuggingFace for:
  - **Families:** Gemma 3, Qwen3, Qwen2.5, Llama-2/3, Mistral, GPT-2, and
    Mixtral (sparse-MoE).
  - **Axes:** RMSNorm/LayerNorm · RoPE (incl. llama3 frequency scaling)/learned
    positions · gated/non-gated/sparse-MoE MLP · full/sliding-window attention ·
    tied/untied heads · optional QKV/output bias · Linear/Conv1D layouts.
  - Public surface: `Load`, `LoadWeights`/`LoadWeightsFromFS`, `Model.Generate`
    (streaming), `Sampler` (temperature/top-k/top-p), `KVCache`, the `Backend`
    seam (`NewBackend`), and the `Config`/`Architecture` descriptors.
- **`tokenizer` package** — the BPE tokenizers the decoder LLMs ship, loaded
  from `tokenizer.json` with HF-exact id parity as the gate:
  - Gemma byte-fallback SentencePiece-style BPE (`▁` space normalize,
    `<0xNN>` fallback).
  - GPT-2 / Llama-3 / Qwen byte-level BPE (NFC normalize, GPT-2 split-regex
    pretokenizer, byte→printable-rune map).
  - Family auto-detected from `tokenizer.json`; special tokens resolved from
    `tokenizer_config.json`. Public surface: `Load`, `Tokenizer`,
    `SpecialTokens`, `ChatStyle`.
- **GGUF support** — self-describing quantized checkpoints (`embed/gguf.go`,
  `decoder/gguf.go`): GGUF v2/v3 container parse + block dequant for F32, F16,
  Q8_0, Q4_0, Q4_K, Q6_K. A bare `.gguf` loads with no sidecar config or
  safetensors. The llama.cpp interleaved q/k RoPE layout is un-permuted back to
  HF `rotate_half`. Validated vs the f32 oracle on TinyLlama: Q8_0 cosine
  0.99996, Q4_0 0.9944, **Q4_K_M 0.9975** (the most-downloaded laptop quant).
- **int8 weight quantization** for the decoder (`--quant int8`).
- **WebGPU backend** for the decoder — resident weights behind the `Backend`
  seam, swappable without touching the forward pass.
- **`internal/linalg`** — shared SIMD matmul/dot kernels (AVX2/FMA on amd64,
  NEON on arm64) and int8 quant helpers, factored out of `encoder` so both
  `encoder` and `decoder` share one accelerated path.
- **`encoder` acceleration** — SIMD/parallel/GPU matmul, plus `ann` HNSW
  approximate index and `fuse` RRF fusion shipped alongside.
- **`demo/gemma` and `demo/gemma-web`** — CLI and stdlib `net/http` + SSE web
  chat front-ends for the decoder.
- **`chunk/treesitter`** — Dart added to the tree-sitter language mapping.

### Changed

- `encoder`'s SIMD dot/matmul kernels moved to `internal/linalg`
  (`dot_arm64.s`, `dot_test.go`); no public-API change for `encoder` consumers.
- Bumped `github.com/odvcencio/gotreesitter` to `v0.20.0-rc3`.
- Applied Go 1.26 modernizers (`go fix ./...`).

## [0.1.1] — 2026-06-02

### Added

- `bm25.Index.IDF(term)` and `bm25.Index.DF(term)` — public read-only accessors
  mirroring the internal `idf` used by query scoring (IDF for ranking, raw DF
  for frequency filtering). Pure additive; no behavior change.

## [0.1.0] — 2026-05-30

### Added

- Initial release, extracted from [`ken`](https://github.com/townsendmerino/ken)
  per ken's ADR-034. Eight packages: `topk`, `ann`, `bm25`, `embed`, `encoder`,
  `chunk` (+ `regex`/`markdown`/`treesitter`).
- Numerical contracts: `embed` golden cosine 1.000000 vs Model2Vec; `encoder`
  golden cosine 1.000000 vs PyTorch+MPS CodeRankEmbed. See
  [README.md](README.md) for stability tiers.

[Unreleased]: https://github.com/townsendmerino/aikit/compare/v2.4.0...HEAD
[2.4.0]: https://github.com/townsendmerino/aikit/compare/v2.3.3...v2.4.0
[2.3.3]: https://github.com/townsendmerino/aikit/compare/v2.3.2...v2.3.3
[2.3.2]: https://github.com/townsendmerino/aikit/compare/v2.3.1...v2.3.2
[2.3.1]: https://github.com/townsendmerino/aikit/compare/v2.3.0...v2.3.1
[2.3.0]: https://github.com/townsendmerino/aikit/compare/v2.2.4...v2.3.0
[2.2.4]: https://github.com/townsendmerino/aikit/compare/v2.2.3...v2.2.4
[2.2.1]: https://github.com/townsendmerino/aikit/compare/v2.2.0...v2.2.1
[2.2.0]: https://github.com/townsendmerino/aikit/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/townsendmerino/aikit/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/townsendmerino/aikit/compare/v1.92.0...v2.0.0
[1.92.0]: https://github.com/townsendmerino/aikit/compare/v1.91.0...v1.92.0
[1.91.0]: https://github.com/townsendmerino/aikit/compare/v1.90.0...v1.91.0
[1.90.0]: https://github.com/townsendmerino/aikit/compare/v1.89.0...v1.90.0
[1.89.0]: https://github.com/townsendmerino/aikit/compare/v1.88.0...v1.89.0
[1.88.0]: https://github.com/townsendmerino/aikit/compare/v1.87.0...v1.88.0
[1.87.0]: https://github.com/townsendmerino/aikit/compare/v1.86.1...v1.87.0
[1.86.1]: https://github.com/townsendmerino/aikit/compare/v1.86.0...v1.86.1
[1.86.0]: https://github.com/townsendmerino/aikit/compare/v1.85.0...v1.86.0
[1.85.0]: https://github.com/townsendmerino/aikit/compare/v1.84.0...v1.85.0
[1.84.0]: https://github.com/townsendmerino/aikit/compare/v1.83.0...v1.84.0
[1.83.0]: https://github.com/townsendmerino/aikit/compare/v1.82.0...v1.83.0
[1.82.0]: https://github.com/townsendmerino/aikit/compare/v1.81.0...v1.82.0
[1.81.0]: https://github.com/townsendmerino/aikit/compare/v1.80.0...v1.81.0
[1.80.0]: https://github.com/townsendmerino/aikit/compare/v1.79.0...v1.80.0
[1.79.0]: https://github.com/townsendmerino/aikit/compare/v1.78.0...v1.79.0
[1.78.0]: https://github.com/townsendmerino/aikit/compare/v1.77.0...v1.78.0
[1.77.0]: https://github.com/townsendmerino/aikit/compare/v1.76.0...v1.77.0
[1.76.0]: https://github.com/townsendmerino/aikit/compare/v1.75.0...v1.76.0
[1.75.0]: https://github.com/townsendmerino/aikit/compare/v1.74.0...v1.75.0
[1.74.0]: https://github.com/townsendmerino/aikit/compare/v1.73.0...v1.74.0
[1.73.0]: https://github.com/townsendmerino/aikit/compare/v1.72.0...v1.73.0
[1.72.0]: https://github.com/townsendmerino/aikit/compare/v1.71.0...v1.72.0
[1.71.0]: https://github.com/townsendmerino/aikit/compare/v1.70.2...v1.71.0
[1.70.2]: https://github.com/townsendmerino/aikit/compare/v1.70.1...v1.70.2
[1.70.1]: https://github.com/townsendmerino/aikit/compare/v1.70.0...v1.70.1
[1.70.0]: https://github.com/townsendmerino/aikit/compare/v1.69.0...v1.70.0
[1.69.0]: https://github.com/townsendmerino/aikit/compare/v1.68.0...v1.69.0
[1.68.0]: https://github.com/townsendmerino/aikit/compare/v1.67.1...v1.68.0
[1.67.1]: https://github.com/townsendmerino/aikit/compare/v1.67.0...v1.67.1
[1.67.0]: https://github.com/townsendmerino/aikit/compare/v1.66.0...v1.67.0
[1.66.0]: https://github.com/townsendmerino/aikit/compare/v1.65.0...v1.66.0
[1.65.0]: https://github.com/townsendmerino/aikit/compare/v1.64.0...v1.65.0
[1.64.0]: https://github.com/townsendmerino/aikit/compare/v1.63.0...v1.64.0
[1.63.0]: https://github.com/townsendmerino/aikit/compare/v1.62.0...v1.63.0
[1.62.0]: https://github.com/townsendmerino/aikit/compare/v1.61.0...v1.62.0
[1.61.0]: https://github.com/townsendmerino/aikit/compare/v1.60.0...v1.61.0
[1.60.0]: https://github.com/townsendmerino/aikit/compare/v1.59.0...v1.60.0
[1.59.0]: https://github.com/townsendmerino/aikit/compare/v1.58.0...v1.59.0
[1.58.0]: https://github.com/townsendmerino/aikit/compare/v1.57.0...v1.58.0
[1.57.0]: https://github.com/townsendmerino/aikit/compare/v1.56.1...v1.57.0
[1.56.1]: https://github.com/townsendmerino/aikit/compare/v1.56.0...v1.56.1
[1.56.0]: https://github.com/townsendmerino/aikit/compare/v1.55.0...v1.56.0
[1.55.0]: https://github.com/townsendmerino/aikit/compare/v1.54.0...v1.55.0
[1.54.0]: https://github.com/townsendmerino/aikit/compare/v1.53.0...v1.54.0
[1.53.0]: https://github.com/townsendmerino/aikit/compare/v1.52.0...v1.53.0
[1.52.0]: https://github.com/townsendmerino/aikit/compare/v1.51.1...v1.52.0
[1.51.1]: https://github.com/townsendmerino/aikit/compare/v1.51.0...v1.51.1
[1.51.0]: https://github.com/townsendmerino/aikit/compare/v1.50.2...v1.51.0
[1.50.2]: https://github.com/townsendmerino/aikit/compare/v1.50.1...v1.50.2
[1.50.1]: https://github.com/townsendmerino/aikit/compare/v1.50.0...v1.50.1
[1.50.0]: https://github.com/townsendmerino/aikit/compare/v1.49.0...v1.50.0
[1.49.0]: https://github.com/townsendmerino/aikit/compare/v1.48.0...v1.49.0
[1.48.0]: https://github.com/townsendmerino/aikit/compare/v1.47.1...v1.48.0
[1.47.1]: https://github.com/townsendmerino/aikit/compare/v1.47.0...v1.47.1
[1.47.0]: https://github.com/townsendmerino/aikit/compare/v1.46.0...v1.47.0
[1.46.0]: https://github.com/townsendmerino/aikit/compare/v1.45.1...v1.46.0
[1.45.1]: https://github.com/townsendmerino/aikit/compare/v1.45.0...v1.45.1
[1.45.0]: https://github.com/townsendmerino/aikit/compare/v1.44.0...v1.45.0
[1.44.0]: https://github.com/townsendmerino/aikit/compare/v1.43.0...v1.44.0
[1.43.0]: https://github.com/townsendmerino/aikit/compare/v1.42.0...v1.43.0
[1.42.0]: https://github.com/townsendmerino/aikit/compare/v1.41.0...v1.42.0
[1.41.0]: https://github.com/townsendmerino/aikit/compare/v1.40.0...v1.41.0
[1.40.0]: https://github.com/townsendmerino/aikit/compare/v1.39.1...v1.40.0
[1.39.1]: https://github.com/townsendmerino/aikit/compare/v1.39.0...v1.39.1
[1.39.0]: https://github.com/townsendmerino/aikit/compare/v1.38.0...v1.39.0
[1.38.0]: https://github.com/townsendmerino/aikit/compare/v1.37.0...v1.38.0
[1.37.0]: https://github.com/townsendmerino/aikit/compare/v1.36.0...v1.37.0
[1.36.0]: https://github.com/townsendmerino/aikit/compare/v1.35.0...v1.36.0
[1.35.0]: https://github.com/townsendmerino/aikit/compare/v1.34.0...v1.35.0
[1.34.0]: https://github.com/townsendmerino/aikit/compare/v1.33.0...v1.34.0
[1.33.0]: https://github.com/townsendmerino/aikit/compare/v1.32.0...v1.33.0
[1.32.0]: https://github.com/townsendmerino/aikit/compare/v1.31.0...v1.32.0
[1.31.0]: https://github.com/townsendmerino/aikit/compare/v1.30.0...v1.31.0
[1.30.0]: https://github.com/townsendmerino/aikit/compare/v1.29.0...v1.30.0
[1.29.0]: https://github.com/townsendmerino/aikit/compare/v1.28.0...v1.29.0
[1.28.0]: https://github.com/townsendmerino/aikit/compare/v1.27.0...v1.28.0
[1.27.0]: https://github.com/townsendmerino/aikit/compare/v1.26.0...v1.27.0
[1.26.0]: https://github.com/townsendmerino/aikit/compare/v1.25.0...v1.26.0
[1.25.0]: https://github.com/townsendmerino/aikit/compare/v1.24.0...v1.25.0
[1.24.0]: https://github.com/townsendmerino/aikit/compare/v1.23.0...v1.24.0
[1.23.0]: https://github.com/townsendmerino/aikit/compare/v1.22.0...v1.23.0
[1.22.0]: https://github.com/townsendmerino/aikit/compare/v1.21.0...v1.22.0
[1.21.0]: https://github.com/townsendmerino/aikit/compare/v1.20.0...v1.21.0
[1.19.0]: https://github.com/townsendmerino/aikit/compare/v1.18.0...v1.19.0
[1.18.0]: https://github.com/townsendmerino/aikit/compare/v1.17.1...v1.18.0
[1.17.1]: https://github.com/townsendmerino/aikit/compare/v1.17.0...v1.17.1
[1.17.0]: https://github.com/townsendmerino/aikit/compare/v1.16.0...v1.17.0
[1.16.0]: https://github.com/townsendmerino/aikit/compare/v1.15.0...v1.16.0
[1.15.0]: https://github.com/townsendmerino/aikit/compare/v1.14.0...v1.15.0
[1.14.0]: https://github.com/townsendmerino/aikit/compare/v1.13.0...v1.14.0
[1.13.0]: https://github.com/townsendmerino/aikit/compare/v1.12.0...v1.13.0
[1.12.0]: https://github.com/townsendmerino/aikit/compare/v1.11.0...v1.12.0
[1.11.0]: https://github.com/townsendmerino/aikit/compare/v1.10.1...v1.11.0
[1.10.1]: https://github.com/townsendmerino/aikit/compare/v1.10.0...v1.10.1
[1.10.0]: https://github.com/townsendmerino/aikit/compare/v1.9.0...v1.10.0
[1.9.0]: https://github.com/townsendmerino/aikit/compare/v1.8.1...v1.9.0
[1.8.1]: https://github.com/townsendmerino/aikit/compare/v1.8.0...v1.8.1
[1.8.0]: https://github.com/townsendmerino/aikit/compare/v1.7.3...v1.8.0
[1.7.3]: https://github.com/townsendmerino/aikit/compare/v1.7.2...v1.7.3
[1.7.2]: https://github.com/townsendmerino/aikit/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/townsendmerino/aikit/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/townsendmerino/aikit/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/townsendmerino/aikit/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/townsendmerino/aikit/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/townsendmerino/aikit/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/townsendmerino/aikit/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/townsendmerino/aikit/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/townsendmerino/aikit/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/townsendmerino/aikit/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/townsendmerino/aikit/compare/v1.0.1...v1.1.0
[1.0.1]: https://github.com/townsendmerino/aikit/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/townsendmerino/aikit/compare/v0.5.2...v1.0.0
[0.5.2]: https://github.com/townsendmerino/aikit/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/townsendmerino/aikit/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/townsendmerino/aikit/compare/v0.4.2...v0.5.0
[0.4.2]: https://github.com/townsendmerino/aikit/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/townsendmerino/aikit/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/townsendmerino/aikit/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/townsendmerino/aikit/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/townsendmerino/aikit/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/townsendmerino/aikit/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/townsendmerino/aikit/releases/tag/v0.1.0
